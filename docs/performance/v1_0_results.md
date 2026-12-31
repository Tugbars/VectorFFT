# VectorFFT v1.0 — performance results

Host: **i9-14900KF**, comparator MKL. Zen 4 results:
[v1_0_Zen4_results.md](v1_0_Zen4_results.md) (not comparable).

## 1. vs MKL — 1D C2C

```
Category              Cells    Min   Median    Max   Mean
─────────────────────────────────────────────────────────
Small (N≤128)            15   2.60×   4.28× 15.33×  5.98×
Power-of-2               29   1.10×   1.86×  3.04×  1.96×
Composite                43   1.62×   2.85×  4.51×  2.93×
Odd composite            26   2.26×   3.47×  5.16×  3.36×
Mixed deep               35   1.66×   2.71×  5.78×  2.89×
Prime powers             25   1.67×   2.69×  4.16×  2.76×
Genfft (R=11/13)         17   1.65×   2.79×  3.75×  2.63×
Rader primes             24   1.29×   2.34×  3.85×  2.36×
Bluestein primes         24   1.02×   1.55×  3.52×  1.74×
─────────────────────────────────────────────────────────
OVERALL                 238   1.02×   2.64× 15.33×  2.83×

Wins vs MKL: 238/238 (100%)
```

### Arbitrary K — odd / non-multiple-of-VW batch (single-thread)

```
 N      plan (calibrated)    K=32 rem0   K=33 rem1   K=31 rem3   | CSV baked K=32
──────────────────────────────────────────────────────────────────────────────────
 64     8x8/DIT              3.43×       2.69×       2.65×       | 3.03×
 128    4x32/DIF             1.92×*      2.30×       (noisy)     | 3.26×
 256    4x8x8/DIT            1.31×       2.27×       (noisy)     | 3.04×
 512    4x4x32/DIF           2.09×       1.78×       2.46×       | 1.98×
 1024   4x4x8x8/DIT          1.19×       1.63×       1.64×       | 2.75×
 4096   4x4x4x8x8/DIT        2.70×*      1.48×       1.52×       | 2.57×
```

### Multi-threaded — vs MKL at T=8

```
 N      K    dag-T8 (ns)  MKL-T8 (ns)  dag/MKL
─────────────────────────────────────────────
 8      256         571       23,906   41.90×
 64     256       8,140       46,266    5.68×
 256    256      45,560      128,653    2.82×
 1024   256     224,288      694,963    3.10×
 4096   256     696,100    3,387,937    4.87×
 256    32        8,715       19,634    2.25×
 1024   32       50,375       66,834    1.33×
 4096   32      233,233      405,020    1.74×
```

### Multi-threaded — INTERLEAVED transform-contiguous batch at T=8

```
 N      K    ours-T8   ours-T1    MKL-T8    MKL-T1 | vs MKL best  our scale  MKL scale
────────────────────────────────────────────────────────────────────────────────────
 256    4        607       614     3,573       673 |     1.11×      1.01×      0.19×
 512    4      1,146     2,271     6,626     1,419 |     1.24×      1.98×      0.21×
 1024   4      1,667     4,036     8,378     3,415 |     2.05×      2.42×      0.41×
 4096   4      4,973    16,199    31,433    15,266 |     3.07×      3.26×      0.49×
 16384  4     20,013    80,390   114,647    89,490 |     4.47×      4.02×      0.78×
 65536  4    137,438   494,375   568,275   581,750 |     4.13×      3.60×      1.02×
 256    8      1,012     1,170    19,933     1,268 |     1.25×      1.16×      0.06×
 512    8      1,080     4,879    23,064     2,911 |     2.69×      4.52×      0.13×
 1024   8      2,457     8,339    25,125     6,713 |     2.73×      3.39×      0.27×
 4096   8      5,138    33,352    60,036    31,823 |     6.19×      6.49×      0.53×
 16384  8     20,593   173,900   223,613   203,280 |     9.87×      8.44×      0.91×
 65536  8    113,550   919,550 1,127,175 1,042,487 |     9.18×      8.10×      0.92×
 256    32     1,673     4,704    25,034     4,991 |     2.98×      2.81×      0.20×
 512    32     2,758    17,056    32,020    11,190 |     4.06×      6.18×      0.35×
 1024   32     6,449    33,274    46,897    27,995 |     4.34×      5.16×      0.60×
 4096   32    18,240   153,947   188,880   170,467 |     9.35×      8.44×      0.90×
 16384  32    85,187   757,650   869,825   875,550 |    10.21×      8.89×      1.01×
 65536  32 1,182,062 4,126,425 7,977,025 8,091,300 |     6.75×      3.49×      1.01×
────────────────────────────────────────────────────────────────────────────────────
ns/call. "scale" = that engine's OWN T1/T8 (8.00 = perfect on 8 cores).
```

### INTERLEAVED transform-contiguous batch — K=3 at one thread (2026-09-29)

Three transforms end to end (transform t at `z[2tN .. 2(t+1)N)`), natural order, out
of place, one thread on both sides: ours through the front door (`howmany = 3`,
`VFFT_BATCH_TRANSFORM_CONTIGUOUS`), MKL with `NUMBER_OF_TRANSFORMS = 3`,
`DISTANCE = N` on the same memory. The probe (retired 2026-09-30): core 2 pinned with its
SMT sibling held, 15 rounds with the arms in alternating order, each the minimum of 5
batches, median. Our batch runs as three K=1 transforms, so every stage of an odd N runs
its one-column remainder in each of them. Output matches MKL to 1e-15 everywhere.
Measured on the kernels with the AVX2 remainder and odd-frame rules (b6b8d52f); it
supersedes the same day's run on the earlier kernels (529 1.77×, 989 3.27×, 1849 3.91×).

```
 N      factors      ours (ns)    MKL (ns)   vs MKL
──────────────────────────────────────────────────
 1024   2^10            2,300       2,433    1.06×
 45     3^2·5             101         136    1.34×
 99     3^2·11            241         326    1.35×
 121    11^2              307         359    1.17×
 529    23^2            3,808       8,292    2.18×
 989    23·43           6,629      25,757    3.89×
 999    3^3·37         11,200      16,925    1.51×
 1025   5^2·41          6,114      19,571    3.20×
 1073   29·37           8,220      27,320    3.32×
 1849   43^2           14,900      67,850    4.55×
 3025   5^2·11^2       17,525      17,525    1.00×
```

MKL's batched call costs 0.93–1.00× its three K=1 calls (the batch saves the most at
N ≤ 121).

### Lane-major batches — 1D c2c, r2c and c2r vs MKL's lane-major batch, T=1 and T=8 (2026-10-15)

K transforms sample-major (element e of transform t at `e·K + t`, the lane-major
geometry, `VFFT_BATCH_LANE_MAJOR`; the default for a real batch), out of place, natural
order. Ours is the column pass down the K lanes;
r2c and c2r run it at N/2 between the pack and the fold. MKL's lane-major batch is its
descriptor with `NUMBER_OF_TRANSFORMS = K`, distance 1 and strides K (the real ones DFTI
REAL with CCE storage). The verdict is `MKL lm / ours lm`. Two reference arms run the same
transforms contiguous (transform t at `t·N`): MKL with distance N, and ours as a loop over
K one-thread K = 1 plans. Canonical bench `gauntlet/bench_1d_vs_mkl.c --lmc2c / --lmr2c /
--lmc2r` (`--mt` for T=8, both sides at 8 threads): one cell per process, core 2 pinned at
HIGH, pace 300 ms, cool 300 ms, both engine orders (the table keeps the order with the
lower ratio), every cell raced cold on a fresh scratch store. ns per batch.

```
      N     K  ours lm ns   MKL lm ns  ratio  MKL contig  ours contig   error
 c2c, one thread
    131  1024     306,043   1,082,000   3.54     972,893     394,900   9.6e-16
    524   256     375,250   2,623,257   6.99   2,546,521     455,179   7.4e-16
   1048    64     179,131   1,306,959   7.30   1,264,386     193,903   8.4e-16
   2101    64     426,229   1,544,821   3.62   1,419,214     524,657   8.1e-16
     53  1024      88,775     112,019   1.26     444,906     136,942   1.3e-15
    256   256      69,333      91,773   1.32      41,380      46,223   2.9e-16
     64  1024      56,673      91,237   1.61      37,760      38,277   2.4e-16
     16  4096      69,623      73,910   1.06      31,190      37,637   3.0e-16
 r2c, one thread
    262  1024     420,912   1,217,863   2.89   1,026,875     427,625   1.3e-15
   1048   256     455,187   2,722,650   5.98   2,619,038     500,600   8.0e-16
   2096    64     240,593   1,351,307   5.62   1,296,150     217,250   8.1e-16
   4202    64     520,900   1,773,613   3.40   1,470,575     562,787   7.9e-16
    106  1024     127,372     518,500   4.07     460,472     162,522   6.8e-16
    512   512     231,962     308,713   1.33     176,325     159,287   2.6e-16
    128  1024      80,353      95,407   1.19      64,300      59,200   2.9e-16
     32  4096      71,680      74,387   1.04      69,580      67,553   1.7e-16
 c2r, one thread
    262  1024     441,512   1,640,063   3.71   1,065,575     429,188   2.0e-15
   1048   256     459,000   2,668,525   5.81   2,517,150     511,025   2.0e-15
   2096    64     210,079   1,325,136   6.31   1,263,164     224,707   1.8e-15
   4202    64     554,325   2,050,863   3.70   1,524,663     573,663   1.9e-15
    106  1024     133,222     691,794   5.19     460,972     156,922   1.9e-15
    512   512     223,112     315,313   1.41     141,138     139,700   7.8e-16
    128  1024      84,393     100,360   1.19      59,173      55,640   5.6e-16
     32  4096      81,167      81,260   1.00      75,747      63,667   4.4e-16
 c2c, eight threads both sides
   1048   256     151,200     691,400   4.57     651,400     919,788   7.8e-16
    524   512     113,763     675,950   5.94     648,150   1,007,338   8.9e-16
    131  1024      41,150     134,379   3.27     122,893     439,750   9.6e-16
    256   512      31,707      29,013   0.92      10,673     189,353   2.7e-16
 r2c, eight threads both sides
   2096   256     251,713     727,150   2.89     699,213   1,056,663   8.4e-16
    262  1024      68,975     155,850   2.26     129,237     426,450   1.3e-15
   1048   512     200,325     713,313   3.56     669,225   1,090,825   9.5e-16
    512   512      75,950      42,450   0.56      21,450     156,963   2.6e-16
 c2r, eight threads both sides
   2096   256     255,975     699,725   2.73     639,450   1,065,225   2.4e-15
    262  1024      88,675     208,825   2.35     134,800     436,600   2.0e-15
   1048   512     212,438     677,750   3.19     631,075   1,035,425   2.2e-15
    512   512      97,112      38,425   0.40      17,487     149,225   7.8e-16
```

"error" is our lane-major output against MKL's, relative. "ours contig" is the loop of
one-thread plans in both tables. Every T=8 row is engaged (the threaded column passes
counted in the timed executes).

- **One thread:** ahead of MKL's lane-major batch at all 24 cells. Where the length (or
  its half, for the real transforms) carries 131 or 191, 2.9× to 7.3×; MKL's contiguous
  batch is 2.4× to 7.1× behind ours there too. At N = 53 c2c 1.26×; the real cells at 106
  4.1× and 5.2×.
- **Smooth lengths, one thread:** 1.0× to 1.6× over MKL's lane-major batch, but the
  contiguous layout is faster for both libraries (256×256 c2c: MKL contiguous 41 µs, ours
  contiguous 46 µs, ours lane-major 69 µs).
- **Eight threads:** 2.3× to 5.9× where the length carries 131. Behind MKL at the power-of-two
  cells: 256×512 c2c 0.92×, 512×512 r2c 0.56×, 512×512 c2r 0.40×.

#### The real batches on the fused strips (2026-10-15)

The same bench and protocol, the real batches after the fused strips landed: each strip
of lanes is packed into a dense per-worker scratch, runs the chain there and is folded
out, one dispatch per execute. The
eight-thread cells that lost were the power-of-two ones, where the chain walked the
scratch plane at a pitch that aliases in cache; the composite cells carry a Rader stage
and were compute-bound. Every cell raced cold on a fresh scratch store.

```
      N     K  ours lm ns   MKL lm ns  ratio  MKL contig  ours contig   error   before
 r2c, one thread
    512   512     199,175     299,863   1.51     175,025     146,312   2.6e-16   1.33
    128  1024      68,947      95,147   1.38      63,867      57,160   2.9e-16   1.19
     32  4096      54,673      74,833   1.37      69,633      67,513   1.7e-16   1.04
 c2r, one thread
    512   512     203,213     301,250   1.48     142,288     126,575   7.8e-16   1.41
    128  1024      81,053     100,420   1.24      59,713      54,160   5.6e-16   1.19
     32  4096      64,440      79,793   1.24      75,640      62,673   4.4e-16   1.00
 r2c, eight threads both sides
    512   512      32,038      45,400   1.42      19,812     162,313   2.6e-16   0.56
   2096   256     154,625     689,162   4.46     650,762     989,725   8.4e-16   2.89
    262  1024      53,325     150,850   2.83     129,150     462,613   1.3e-15   2.26
   1048   512     136,650     700,725   5.13     685,600   1,033,138   9.5e-16   3.56
 c2r, eight threads both sides
    512   512      50,050      40,138   0.80      17,538     127,975   7.8e-16   0.40
   2096   256     180,550     708,350   3.92     658,762     938,825   2.4e-15   2.73
    262  1024      67,675     243,100   3.59     151,563     467,137   2.0e-15   2.35
   1048   512     149,425     681,575   4.56     625,425   1,040,400   2.2e-15   3.19
```

"before" is the ratio of the run above, on the three-pass form. At eight threads
512x512 r2c went from 76 µs to 32 µs and every composite cell gained; c2r 512x512 went
from 97 µs to 50 µs and stays behind MKL's lane-major batch there. One thread gains 1.0x
to 1.3x of its own time.

#### The c2c batch's serial dense tiles (2026-10-15)

The one-thread c2c cells of the run above, after the serial dense tiles landed: the c2c
batch's chain through the same per-worker scratch at one thread, the natural strip with
its leaf scatter or the scrambled strip, at the width the serial race banks; the walk on
the plane stays an arm of that race. The race's own arm times decided each cell: the
tile won at the widest planes (16x4096 by 16 to 64 percent, 64x1024 by 6), tied from
256x256 to 2101x64, and lost by 20 percent at the Rader cells (131x1024, 53x1024), where
the walk serves. Every cell raced cold on a fresh scratch store.

```
      N     K  ours lm ns   MKL lm ns  ratio  MKL contig  ours contig   error   before
 c2c, one thread
    131  1024     302,371   1,079,650   3.57     976,657     400,800   9.6e-16   3.54
    524   256     373,486   2,613,979   7.00   2,545,650     465,214   7.4e-16   6.99
   1048    64     172,093   1,305,959   7.59   1,262,759     188,072   8.4e-16   7.30
   2101    64     412,243   1,533,029   3.72   1,414,714     504,686   8.1e-16   3.62
     53  1024      88,464     111,983   1.27     444,483     134,356   1.3e-15   1.26
    256   256      68,247      90,137   1.32      41,040      46,703   2.9e-16   1.32
     64  1024      52,387      92,357   1.76      34,657      36,747   2.4e-16   1.61
     16  4096      40,780      71,070   1.74      27,333      37,187   3.0e-16   1.06
```

#### The 2D lane-major batch (step 6, 2026-10-15)

K planes of N1 x N2 side by side, element (r, c) of transform t at `z[2 ((r N2 + c) K + t)]`.
Ours is the 2D batch door: the first axis
one column pass over N2 K lanes, the last axis the 1D lane-major batch per block, in role.
MKL's lane-major 2D batch is its 2D descriptor with `NUMBER_OF_TRANSFORMS = K`, distance 1 and
strides {0, N2 K, K}; the verdict is `MKL lm / ours lm`. The reference arms run the same
transforms on contiguous planes: MKL with distance N1 N2, and ours as a loop over K one-plane
2D plans. Canonical bench `gauntlet/bench_1d_vs_mkl.c --lm2d` (`--mt` for T=8, both sides at 8
threads), the lane-major protocol: one cell per process, core 2 pinned at HIGH, pace 300 ms,
cool 300 ms, both engine orders (the table keeps the order with the lower ratio), every cell
raced cold on a fresh scratch store. ns per batch.

```
        N1xN2     K  ours lm ns   MKL lm ns  ratio  MKL contig  ours contig   error
 one thread
      256x256     4     542,563     785,300   1.45     568,675     449,025   6.1e-16
        64x64    16     109,073     111,910   1.03     114,743      91,373   3.3e-16
       131x16     8      38,818     154,670   3.98     138,984      52,248   9.7e-16
       32x256     8     129,633     142,450   1.10     124,983      86,627   4.9e-16
      1024x64     4     583,800     902,650   1.55     716,862     470,913   5.8e-16
      128x128     8     234,353     313,680   1.34     268,033     241,813   6.3e-16
 eight threads both sides
      256x256     8     164,175   1,445,512   8.80     138,325     948,900   9.9e-16
      512x512     4     581,500   3,642,713   6.26     648,925   2,687,912   1.1e-15
      64x1024     8     546,862   1,360,638   2.49     335,613   1,213,150   8.9e-16
      131x256     8     157,025     887,287   5.65     288,862     897,300   8.9e-16
```

"ours contig" is the loop of one-thread one-plane plans in both tables. Every T=8 row is
engaged. One thread: ahead of MKL's lane-major batch at every cell, 4.0x at the prime first
axis; at the smooth cells 1.0x to 1.6x, where the contiguous layout is the faster one for both
libraries at these lane counts. Eight threads: MKL's lane-major 2D batch does not scale (0.9 to
3.6 ms), so 2.5x to 8.8x against it; against MKL's contiguous planes 0.6x to 1.8x. The
eight-thread readings swung up to 3x between the two engine orders at 64x1024 (ours 547 and
188 µs, MKL's contiguous planes 336 and 154), the machine's threaded noise.

#### The 2D lane-major real batch (step 6, 2026-10-15)

K real planes of N1 x N2 side by side, real (r, c) of transform t at `x[(r N2 + c) K + t]`; the
half spectrum is H = N2/2 + 1 bins wide, bin (r, h) of transform t at `z[2 ((r H + h) K + t)]`.
Ours is the 2D real batch door: the last
axis the 1D real lane-major batch per row block (the fused strips), in role, then the first axis
one complex column pass over H K lanes; C2R is the mirror (the column pass first, then the
blocks) and out of place leaves the caller's bins untouched. MKL's lane-major 2D real batch is
its REAL descriptor (CCE storage) with `NUMBER_OF_TRANSFORMS = K`, distance 1, the reals at
strides {0, N2 K, K} and the bins at {0, H K, K}; the verdict is `MKL lm / ours lm`. The
reference arms run the same transforms on contiguous planes: MKL with distance N1 N2 (bins
N1 H), and ours as a loop over K one-plane 2D real plans. Canonical bench
`gauntlet/bench_1d_vs_mkl.c --lm2dr2c` and `--lm2dc2r` (`--mt` for T=8, both sides at 8
threads), the lane-major protocol as above, every cell raced cold on a fresh scratch store.
ns per batch.

```
        N1xN2     K  ours lm ns   MKL lm ns  ratio  MKL contig  ours contig   error
 R2C, one thread
      256x256     4     287,825     287,000   1.00     304,212     264,963   4.2e-16
        64x64    16      43,360      47,377   1.09      51,523      43,557   3.2e-16
       131x16     8      25,326      83,718   3.31      86,423      32,113   8.2e-16
       32x256     8      45,543      50,707   1.11      52,250      43,353   3.4e-16
      1024x64     4     385,663     382,200   0.99     331,900     275,550   3.9e-16
      128x128     8     111,427     106,687   0.96     111,953      98,207   3.6e-16
 C2R, one thread
      256x256     4     270,625     367,437   1.36     372,750     276,962   1.0e-15
        64x64    16      47,430      57,567   1.21      63,347      43,220   7.8e-16
       131x16     8      25,303      85,855   3.39      89,056      31,582   1.7e-15
       32x256     8      47,380      60,240   1.27      73,500      42,203   7.8e-16
      1024x64     4     340,063     407,287   1.20     408,525     265,975   9.4e-16
      128x128     8     149,100     136,107   0.91     155,880      96,327   8.9e-16
 R2C, eight threads both sides
      256x256     8     117,925     398,712   3.38      73,250     622,750   3.4e-16
      512x512     4     210,750   1,531,325   7.27     246,438   1,416,513   3.7e-16
      64x1024     8     123,063     823,625   6.69      72,562     480,725   4.9e-16
      131x256     8      94,662     684,537   7.23     161,963     439,075   9.2e-16
 C2R, eight threads both sides
      256x256     8     110,900     460,400   4.15      84,950     506,538   1.0e-15
      512x512     4     194,650   2,049,387  10.53     267,050   1,332,225   1.1e-15
      64x1024     8     126,163     464,625   3.68      79,900     442,025   1.2e-15
      131x256     8      74,350     699,988   9.41     160,688     417,663   2.3e-15
```

"ours contig" is the loop of one-thread one-plane plans in both tables. Every T=8 row is
engaged. One thread: R2C level with MKL's lane-major real batch at the smooth cells (0.96x to
1.11x) and 3.3x at the prime first axis; C2R 1.2x to 1.4x at the smooth cells, 3.4x at the prime
one, 0.91x at 128x128x8, the one cell behind. Our own contiguous loop is the faster of our two
forms at the tall and the square smooth cells (1024x64x4 by 1.4x R2C and 1.3x C2R, 128x128x8 by
1.1x and 1.5x), the strips' pack and fold and the column pass over H K lanes against the
one-plane real plan. Eight threads: MKL's lane-major 2D real batch does not scale (0.4 to
2.0 ms), so 3.4x to 7.3x R2C and 3.7x to 10.5x C2R against it; against MKL's contiguous planes
0.6x to 1.7x R2C and 0.6x to 2.2x C2R, ahead at 512x512x4 and the prime first axis, behind at
256x256x8 and 64x1024x8 where MKL's contiguous planes run in 73 to 85 us.

#### The 3D lane-major batch (step 6, 2026-10-15)

K volumes of N1 x N2 x N3 side by side, element (i, j, k) of transform t at
`z[2 ((i N2 N3 + j N3 + k) K + t)]`. Ours is the 2D batch door one rank up:
the first axis one column pass over
N2 N3 K lanes, then N1 blocks of the lane-major 2D batch at (N2, N3, K) as the child in role.
MKL's lane-major 3D batch is its 3D descriptor with `NUMBER_OF_TRANSFORMS = K`, distance 1 and
strides {0, N2 N3 K, N3 K, K}; the verdict is `MKL lm / ours lm`. The reference arms run the
same transforms on contiguous volumes: MKL with distance N1 N2 N3, and ours as a loop over K
one-volume 3D plans (the 3D interleaved tier serves one transform per plan). Canonical bench
`gauntlet/bench_1d_vs_mkl.c --lm3d` (`--mt` for T=8, both sides at 8 threads), the lane-major
protocol as above, every cell raced cold on a fresh scratch store. ns per batch.

```
     N1xN2xN3     K  ours lm ns   MKL lm ns  ratio  MKL contig  ours contig   error
 one thread
     32x32x32     4     291,920     929,620   3.19     263,280     203,560   4.8e-16
     16x16x64     8     291,320   1,195,953   4.11     222,527     208,847   4.0e-16
     31x16x16     8     157,500     460,042   2.92     320,390     170,823   6.5e-16
     64x16x16     4     116,927     427,013   3.65     115,523      91,733   3.1e-16
      8x64x64     8     579,688   2,452,263   4.23     568,413     493,625   6.5e-16
     24x24x24     4      92,128     342,142   3.71     145,192      78,711   4.5e-16
 eight threads both sides
     64x64x64     4     466,787   1,596,100   3.42     459,375   2,496,888   1.2e-15
    32x128x64     4     414,400   1,473,363   3.56     441,850   2,622,838   1.0e-15
    131x32x32     8     555,462   3,097,837   5.58   1,216,988   3,862,950   8.3e-16
    16x64x256     4     407,562   1,248,350   3.06     436,150   2,561,263   1.2e-15
```

"ours contig" is the loop of one-thread one-volume plans in both tables. Every T=8 row is
engaged. One thread: 2.9x to 4.2x ahead of MKL's lane-major 3D batch at every cell; against
MKL's contiguous volumes 0.8x to 1.0x at the smooth cells, 1.6x at 24x24x24 and 2.0x at the
prime first axis. Our own one-volume loop is the faster of our two forms at every smooth
one-thread cell (by 1.2x to 1.4x): the batch runs three column passes with the 2D child's
pack and tiles against the one-volume plan's fused walk, and only the prime first axis turns
that around. Eight threads: MKL's lane-major 3D batch does not scale (1.2 to 3.1 ms), so 3.1x
to 5.6x against it; MKL's contiguous batch threads well, and against it the lane-major batch
is level at the smooth cells (0.98x to 1.19x) and 2.2x at the prime first axis.

#### The 3D lane-major real batch (step 6, 2026-10-19)

K real volumes of N1 x N2 x N3 side by side, real (i, j, k) of transform t at
`x[((i N2 + j) N3 + k) K + t]`; the half spectrum is H = N3/2 + 1 bins wide, bin (i, j, f) of
transform t at `z[2 (((i N2 + j) H + f) K + t)]`. Ours is the 3D real batch door:
the last two axes N1 blocks of the
lane-major 2D real batch at (N2, N3, K), the child in role, then the first axis one complex
column pass over N2 H K lanes; C2R is the mirror (the column pass first, then the blocks) and
out of place leaves the caller's bins untouched. MKL's lane-major 3D real batch is its REAL
descriptor (CCE storage) with `NUMBER_OF_TRANSFORMS = K`, distance 1, the reals at strides
{0, N2 N3 K, N3 K, K} and the bins at {0, N2 H K, H K, K}; the verdict is `MKL lm / ours lm`.
The contiguous arms run the same transforms on contiguous volumes (volume t at t N1 N2 N3
reals, its bins at t 2 N1 N2 H doubles): MKL with distance N1 N2 N3 (bins N1 N2 H), and ours
through the volume queue, one plan at howmany = K on `VFFT_BATCH_CONTIGUOUS` (the served door,
not a loop); the second verdict is `MKL contig / ours contig`. Canonical bench
`gauntlet/bench_1d_vs_mkl.c --lm3dr2c` and `--lm3dc2r` (`--mt` for T=8, both sides at 8
threads), the lane-major protocol as above, every cell raced cold on a fresh scratch store per
group (the C2R groups on stores of their own, so their rows raced cold instead of replaying the
R2C's). ns per batch; the error column is the lane-major door's against MKL's lane-major
result (the contiguous arm's against MKL's contiguous result is at the same level, 3e-16 to
2.6e-15).

```
     N1xN2xN3     K  ours lm ns   MKL lm ns  ratio ours contig  MKL contig  ratio     error
 R2C, one thread
     32x32x32     4     141,027     495,540   3.51     119,213     121,353   1.02   3.2e-16
     16x16x64     8      91,507     517,533   5.66      91,673     141,133   1.54   3.9e-16
     31x16x16     8     101,826     435,223   4.27     106,365     203,090   1.91   5.4e-16
     64x16x16     4      85,230     313,913   3.68      46,263      88,037   1.90   3.7e-16
      8x64x64     8     213,937   1,300,713   6.08     207,200     367,225   1.77   3.6e-16
     24x24x24     4      54,589     247,044   4.53      66,258     107,306   1.62   5.5e-16
 R2C, eight threads both sides
     64x64x64     4     237,287   1,542,150   6.50     183,213     191,288   1.04   4.5e-16
    32x128x64     4     234,963   1,469,887   6.26     198,062     186,963   0.94   4.8e-16
    131x32x32     8     359,287   1,768,050   4.92     260,850     709,725   2.72   1.7e-15
    16x64x256     4     201,013   1,505,712   7.49     169,537     178,112   1.05   5.6e-16
```

```
     N1xN2xN3     K  ours lm ns   MKL lm ns  ratio ours contig  MKL contig  ratio     error
 C2R, one thread
     32x32x32     4     151,740     431,313   2.84     117,167     137,993   1.18   9.4e-16
     16x16x64     8     126,027     511,147   4.06     110,467     145,760   1.32   8.9e-16
     31x16x16     8      98,719     357,642   3.62      66,519     204,252   3.07   1.2e-15
     64x16x16     4      79,840     217,880   2.73      51,247      89,850   1.75   8.9e-16
      8x64x64     8     278,387   1,181,587   4.24     218,113     479,725   2.20   1.0e-15
     24x24x24     4      61,853     205,978   3.33      56,925      93,961   1.65   1.4e-15
 C2R, eight threads both sides
     64x64x64     4     222,512   1,014,637   4.56     179,562     200,037   1.11   1.3e-15
    32x128x64     4     203,712   1,104,088   5.42     189,938     242,712   1.28   1.4e-15
    131x32x32     8     344,850   1,283,500   3.72     252,100     859,025   3.41   2.7e-15
    16x64x256     4     216,925   1,287,763   5.94     159,263     205,913   1.29   1.2e-15
```

"ours contig" is the volume queue at the row's thread count in both tables. Every T=8 row is
engaged on both doors: the batch door's first-axis column pass ran threaded (R2C 82, 107, 104
and 104 threaded passes over the timed run at the four cells in table order, C2R 100, 107, 117
and 104), and the queue served 64x64x64x4 and 32x128x64x4 R2C through its groups arm (four
groups of two threads, one volume each: 153 and 103 group executes), the other smooth cells
through its loop arm with the one-volume plan's own threaded passes (R2C 432, C2R 536, 424 and
436) and the prime first axis through its queued arm (99 queued dispatches in each direction).
One thread: R2C 3.5x to 6.1x
ahead of MKL's lane-major 3D real batch at every cell, C2R 2.7x to 4.2x; the volume queue
against MKL's contiguous volumes 1.0x at 32x32x32x4 and 1.5x to 1.9x at the other R2C cells,
1.2x to 3.1x C2R. Our own volume queue is the faster of our two forms at the tall and the
cubic cells (64x16x16x4 by 1.8x R2C and 1.6x C2R, 32x32x32x4 by 1.2x and 1.3x) and at every
C2R cell; the lane-major door is level with it at 16x16x64x8, 31x16x16x8 and 8x64x64x8 R2C
and 1.2x ahead at 24x24x24x4 R2C. Against MKL's contiguous volumes the lane-major door itself
runs 0.86x at 32x32x32x4 and 1.0x to 2.0x at the other R2C cells, 0.91x and 1.1x to 2.1x C2R.
Eight threads: MKL's lane-major 3D real batch does not scale (1.0 to 1.8 ms), so 4.9x to 7.5x
R2C and 3.7x to 5.9x C2R against it; MKL's contiguous batch threads well, and against it the
volume queue is level at the smooth R2C cells (1.04x at 64x64x64x4, 0.94x at 32x128x64x4 and
1.05x at 16x64x256x4; the first two rows re-raced on 2026-10-19 with the queue's groups arm and
the one-volume tier's stage-wise axis 0 in place) and 2.7x at the prime first axis, C2R 1.1x to
1.3x at the smooth cells and 3.4x at the prime one.

### Natural order — in-place (single-thread)

```
 N      K    mode     vfft ns   dag/MKL   chain / note
────────────────────────────────────────────────────────────────────────
 64     4    FREE         141     2.28×    radix-64 leaf — zero reorder
 100    4    PSWAP        295     2.72×    10·10  (odd-radix palindrome)
 128    4    PURE         508     1.27×    8·16   (cycle-follow reorder)
 250    4    PURE       1,079     1.84×    10·25
 256    4    PSWAP        899     1.35×    16·16  palindrome
 512    4    PSWAP      1,892     1.68×    8·8·8  palindrome
 1024   4    PSWAP      6,033     1.23×    4·64·4 injected — MKL's best-tuned cell (pow2)
────────────────────────────────────────────────────────────────────────
 128    32   PURE       2,751     2.09×    4·32
 512    32   PURE      15,554     1.61×    4·4·32
────────────────────────────────────────────────────────────────────────
 median               ~1.68×    (9/9 win)
```

### Order × placement — the K=1 INTERLEAVED grid

| order × placement | sub-2048 (mono ≤64 · il2p/il3p 128–1024) | ≥2048 (cascade tier) |
|---|---|---|
| **NATURAL · in-place** | native — `VFFT_NAT_ILP`: il2p/il3p aliased, raced vs convert at create, banked `@nat` | native — `VFFT_NAT_ZCASC`: `stfn` natural-terminator cascade, **no reorder pass**, raced vs tape, banked `@nat` |
| **NATURAL · OOP** | native — same IL engines, `z_in → z_out` | native — natord cascade via `@natoop` verdict + create race |
| **SCRAMBLED · in-place** | native — **identity rule**: served by the natural-native engines (the identity permutation is contract-legal; bits identical to natural, gated `IDENT`) | native — ZTURN-S digit-scrambled comb (kind-4 verdict); the comb is a REAL permutation (A3-gated) |
| **SCRAMBLED · OOP** | native — identity rule, same engines (`scr==nat` EXACT, gated) | native — kind-4 cascade attaches to the OOP handle, matched-permutation roundtrip |

```
  N       NATURAL in-place   NATURAL OOP   SCRAMBLED in-place
──────────────────────────────────────────────────────────────
  128        0.91            1.05         (= NAT bits)
  256       0.85–0.86       1.00         (= NAT bits)
  512       0.78–0.80      0.98–1.00      (= NAT bits)
  1024      0.91–0.95      ~0.95–parity     (= NAT bits)
  2048      1.09–1.16       0.99–1.11         1.15–1.18
  4096      0.96–0.99       0.91–0.94         1.02–1.04
  8192      1.00–1.03       0.95–0.98         1.05–1.06
  16384     1.02–1.03       0.94–0.98         1.05–1.08
  32768     0.94–0.97       0.88–0.91         1.00–1.02
──────────────────────────────────────────────────────────────
register-file rule (a monolithic R≥32 body holds ~40–64 live values against
AVX2's 16 registers), not a per-cell race. Same-run A/B against the
monolithic arm, pair pinned by wisdom so only the kernels vary, 8 alternating
arms on a pinned core: 1024 −27% (0.65→0.92), 512 −8% (0.70→0.78).
the heuristic balanced pair (16,16) with the measured (8,32), which puts
R=32 in the leaf slot, which the structural rule then blocks — 0.76→0.85.
Fully blocking a (16,16) pair instead was raced and LOST by 4.4%, so radix
choice dominates form choice here.
([tangent_scaled_butterflies.md](tangent_scaled_butterflies.md)) + the wing32
R32 forms + the TURNED store-edge axis
([store_edge_taxonomy.md](store_edge_taxonomy.md) defines T128/T256/M-128 and
the full set), all dp-raced (`calibrate_k1` over the
full form pool; verdicts banked as pair + `il_kv`). Winning rows: 128 = pair
4×32, kv 64 (mono mid + T256 wing32 leaf, 65 ns vs MKL 69); 256 = 16×16, kv 51
(tangent both slots, 136 vs 136); 512 = 16×32, kv 67 (tangent mid + T256 wing32
leaf, 296–297 vs 291–295). Canonical bench `--k1noop`, both flip orders,
cross-engine correctness 3–4e-16. The 2026-08-12 era below (-history) first
crossed 128/256 with tangent-only forms; the wing32 leaf then solved the R32
slot (the old "+32% killed leaf" was an edge×interior interaction, not the
tangent construction) and the TURNED axis picked the store edge per cell.
Historical  numbers: 128 1.04 (8×16, kv 51) · 256 1.01–1.02 · 512 0.87–0.88
(kv 35, pre-wing32) — superseded by the rows above.
848/889/893/901/978/987 ns vs MKL 833/841/854/860/864/873 — **median ratio
0.96, best-vs-best 0.98, one rep at 1.02**. The route is CLASSIC blocked 32×32
**re-raced against the complete form pool** (tangent, wing32, both TURNED
edges) and re-confirmed by the dp with the nearest challenger +4.5% behind:
1024's regime is memory (L1 pending misses ~19× the 512 level, store-latency
bound), where the tangent family's port/instruction levers buy nothing. The
cell's variance is dominated by MKL's own in-place shadow-plane placement
(its floor alone spans 833–873 here; historically 812–905), so the honest
datum is **~0.95-to-parity** — do not quote a third digit. (The 2026-08-12
figure 0.83–0.90 came from a noisier 5-rep set on the same route.)
the in-place figure no longer describes what ships. Sub-2048 in-place and OOP
run the SAME IL engines (see the grid above), so it is expected to track the
OOP column — but it has not been re-measured, and is not quoted as if it had.
```

  | | MKL col32 | ours `n1tb48` |
  |---|--:|--:|
  | instructions | **460** | 563 |
  | fma / bare mul | **68 / 0** | 36 / 20 |
  | naked add+sub | 118 (**63%**) | 152 (73%) |
  | shuffle + xor | **54 + 15** | 82 + 29 |
  | stack ops | **78 (0.42/fp-op)** | 48 (0.23/fp-op) |

### Out-of-place — vs MKL (single-thread)

```
 N       K     kind     plan          dag/MKL
──────────────────────────────────────────────
 8       32    LEAF     —              10.78×
 8       256   MODEB    8               5.67×
 16      32    BAILEY2  4×4             5.97×
 64      256   MODEB    4,4,4           2.11×   (carryover sweep mis-picked BAILEY2 → 0.77×)
 256     256   MODEB    4,4,16          2.09×
 1024    256   MODEB    4,4,4,4,4       1.57×
 4096    32    MODEB    4,4,4,8,8       1.63×
 65536   256   MODEB    4,4,8,16,32     1.40×
──────────────────────────────────────────────
 Min 1.37×   Median 2.01×   Max 10.78×   Mean 2.49×   Wins 31/31
```

### Out-of-place — vs MKL at T=8

```
 N       K     kind     dag/MKL-T8   note
──────────────────────────────────────────────
 8       256   MODEB      38.53×     MKL can't thread tiny batch
 16      32    BAILEY2    45.80×     dag-ST vs MKL-8T
 64      256   MODEB       5.26×
 256     256   MODEB       2.80×
 1024    256   MODEB       2.74×
 4096    256   MODEB       4.86×
 65536   256   MODEB       3.10×
 1024    32    MODEB       1.24×     (min)
──────────────────────────────────────────────
 Min 1.24×   Median 2.80×   Max 45.80×   Wins 31/31
```

### Out-of-place — arbitrary K (odd / non-multiple-of-8 batch)

```
 N      K    rem  kind     order      dag/MKL
─────────────────────────────────────────────
 8      31   3    LEAF     natural    6.32×
 8      33   1    LEAF     natural    6.26×
 16     31   3    BAILEY2  natural    2.99×
 16     33   1    BAILEY2  natural    2.82×
 64     31   3    BAILEY2  natural    1.79×
 64     33   1    BAILEY2  natural    2.06×
 256    31   3    BAILEY2  natural    1.32×
 256    33   1    MODEB    scrambled  1.40×
 1024   31   3    BAILEY2  natural    1.30×
 1024   33   1    BAILEY2  natural    1.36×
```

### K=1 INTERLEAVED — N = 2^a·odd, the ZTURN-T odd band vs MKL (2026-09-15)

```
 N        OOP vfft   OOP MKL   MKL/vfft     IP vfft   IP MKL   MKL/vfft   err
─────────────────────────────────────────────────────────────────────────────
 3072        2,892     5,354     1.85×        3,114    5,259     1.69×   5e-16
 6144        6,208    11,895     1.92×        6,507   11,852     1.82×   4e-16
 12288      13,104    25,080     1.91×       13,983   24,946     1.78×   4e-16
 24576      28,419    55,110     1.94×       29,338   58,179     1.98×   5e-16
 61440      97,606   169,222     1.73×      106,819  156,569     1.47×   6e-16
 245760    633,712 1,102,950     1.74×      615,938 1,112,100    1.81×   6e-16
```

### K=1 INTERLEAVED — every power of two 64..2^23 vs MKL and FFTW, one thread (2026-10-20)

> **Contract:** 1D complex-to-complex FP64, interleaved, natural order, out of place, K = 1, one thread  
> **Competitors:** Intel oneMKL 2025.3 (sequential); FFTW 3.3.10, the repository's own build
> ([`gauntlet/fftw/`](../../gauntlet/fftw/README.md)), FFTW_MEASURE, each run keeping its own FFTW wisdom  
> **Records:** [`c2c_1d_pow2_mkl_20261020`](../../gauntlet/results/c2c_1d_pow2_mkl_20261020/) and
> [`c2c_1d_pow2_fftw_20261020`](../../gauntlet/results/c2c_1d_pow2_fftw_20261020/); 1024 and 65536 re-timed in
> [`c2c_1d_pow2_mkl_retime_20261020`](../../gauntlet/results/c2c_1d_pow2_mkl_retime_20261020/), 131072 in
> [`c2c_1d_pow2_mkl_retime2_20261020`](../../gauntlet/results/c2c_1d_pow2_mkl_retime2_20261020/)

The gauntlet's protocol: one process per length, both engine orders, the caller pinned with its
SMT sibling held, a control cell at 4096 (vs MKL 1.07 to 1.09, vs FFTW 1.38 to 1.42). Every
length's plan replayed from a scratch copy of the shipped wisdom, except the four-step lengths
from 2^19 in the MKL run, raced at create in the run's store and replayed in the FFTW run. The ns
columns are the median of the two engine orders; each x is the comparator's time over ours in
the worse of the two orders.

```
         N  verdict on the row                ours ns     MKL ns      x    FFTW ns      x
        64  pair 4.16                              30         31   1.03         30   0.70
       128  pair 4.32                              67         68   0.98         59   0.92
       256  pair 16.16                            134        137   1.02        124   0.92
       512  pair 16.32                            296        296   0.99        274   0.92
      1024  ZTURN-T 4.8.8.4                       725        840   1.14        740   1.03
      2048  ZTURN-T 8.8.8.4 tile 1024            1602       2078   1.28       2068   1.14
      4096  ZTURN-T 8.8.8.8 tile 2048            3564       3830   1.07       5069   1.41
      8192  ZTURN-T 8.4.8.4.8 tile 1024          7985       8505   1.06      10630   1.33
     16384  ZTURN-T 8.4.4.4.4.8 tile 2048       17756      18956   1.06      24557   1.14
     32768  ZTURN-T 8.4.4.8.8.4 tile 2048       39467      38952   0.97      53627   1.14
     65536  ZTURN-T 8.4.8.4.8.8 tile 1024       91020     114462   1.25     127420   1.42
    131072  ZTURN-T 8.4.4.4.4.8.8 tile 2048     227753     301404   1.28     357180   1.45
    262144  ZTURN-T 8.8.8.8.8.8 tile 1024      564824     723750   1.25     846775   1.39
    524288  four-step 512.1024                1381756    1493375   1.05    2235737   1.57
   1048576  four-step 4096.256                3313612    4216850   1.26    5483118   1.61
   2097152  four-step 4096.512                8376982   11072068   1.31   12438868   1.46
   4194304  four-step 4096.1024              19080575   26115262   1.35   29118806   1.44
   8388608  four-step 4096.2048              43185869   59604500   1.37   62806894   1.48
```

Against MKL: median 1.11x, level or ahead at every length (0.97x at 32768, 0.98x at 128 and
0.99x at 512 are within 3%), 1.25x to 1.37x from 65536 up. Against FFTW: behind at 64 to 512
(0.70x to 0.92x, the pair route), ahead from 1024 up, 1.03x to 1.61x, median 1.36x. Every
output agrees elementwise with the comparator's to 2.7e-15.

### K=1 INTERLEAVED — every power of two 2..2^22 vs MKL, T=8 (2026-09-22)

Both engines at eight threads; the verdict column says how the plan ran.

```
         N   ours T=8    MKL T=8      x  T=8 verdict
         2          4         11   2.84  serial
         4          4         11   2.53  serial
         8          7         12   1.71  serial
        16         10         13   1.27  serial (the threaded arm lost)
        32         17         17   1.00  serial
        64         31         31   0.98  serial
       128         66         68   1.04  serial
       256        135        137   1.01  serial
       512        297        291   0.98  serial
      1024        713        848   1.19  serial (the threaded arm lost)
      2048       1652       2162   1.31  serial (the threaded arm lost)
      4096       3679       3825   1.04  serial (the threaded arm lost)
      8192       4783       8352   1.70  threaded, 3949 MT passes counted
     16384      10804      14645   1.15  threaded, 1661 MT passes counted
     32768      20289      21434   0.98  threaded, 1229 MT passes counted
     65536      25213      42267   1.54  threaded, 487 MT passes counted
    131072      51707      80993   1.49  threaded, 255 MT passes counted
    262144     103363     185388   1.52  threaded, 220 MT passes counted
    524288     271150     363462   1.34  threaded, four-step split 2048
   1048576     578787     893788   1.54  threaded, four-step split 2048
   2097152    1726562    2589850   1.50  threaded, four-step split 2048
   4194304    6328113    6966025   1.10  threaded, four-step split 4096
```

### K=1 INTERLEAVED — HIGH N: non-power-of-two N above 262144 vs MKL, T=1 (2026-10-12)

The four-step's non-power-of-two band: a split with both sides in [64, 16384] raced
against the flat DIT. Canonical bench `--k1noop` (natural order, out of place,
one thread), pinned core 2 + HIGH with the sibling guard, pace 300 ms, cool
300 ms, both flip orders (the two numbers per column), medians, the scratch
store's verdicts. MKL = DFTI, one thread. rt_err = the cross-engine error of
the forward against MKL's.

```
         N  factors         verdict on the row       ours ns (flip 0 / 1)    MKL ns (flip 0 / 1)         x       rt_err
   1000000  2^6 5^6         four-step 1250.800        3428512 /  3445400     6818625 /  7122962   1.99-2.07   7.1e-16
    759375  3^5 5^5         four-step 1875.405        2555750 /  2628937     5098550 /  5294288   2.00-2.01   7.8e-16
    531441  3^12            four-step 6561.81         1738125 /  1739450     2698588 /  2673762   1.54-1.55   9.4e-16
   1049760  2^5 3^8 5       four-step 972.1080        3427613 /  3470875     7575212 /  7744525   2.21-2.23   7.6e-16
    786432  2^18 3          four-step 3072.256        2320450 /  2283488     5297025 /  5287550   2.28-2.32   5.6e-16
   3145728  2^20 3          four-step 3072.1024      13380550 / 13784050    51902300 / 54734625   3.88-3.97   1.0e-15
  12582912  2^22 3          four-step 6144.2048      62865662 / 63094863   238791787 / 238609913  3.78-3.80   1.6e-15
```

At eight threads (`--mt --k1noop`, VFFT_MT=8, MKL at T=8, the pool's block
time the default 200 ms, the bench's caller on core 0), the split raced at T
in the bench process:

```
         N  verdict at T=8                          ours ns (flip 0 / 1)    MKL ns (flip 0 / 1)         x
   1000000  four-step 1000.1000, threaded columns    622662 /   588162       919613 /   949112   1.48-1.61
   3145728  four-step 1536.2048, threaded columns   3861950 /  3825100      4749900 /  4833225   1.23-1.26
  12582912  four-step 8192.1536, super-band 8.64.16 24986988 / 26217288     25976263 / 26224363   1.00-1.04
```

A first pass of these races, with the bench's caller pinned to logical CPU 2
(the core the pool's worker 1 is pinned to), banked serial column passes for
the children (the threaded arms ran 2-3x slower than serial with the caller
and a worker sharing one core) and lost at 1000000 (0.26-0.32x). The pool
places its workers on logical CPUs 2, 4, 6 ... on the assumption that the
caller runs on core 0; a caller pinned onto a worker's core collides with it.

Every one-thread cell wins at both flip orders. In place at 1000000 the race banked the
flat DIT (10.8 ms unpinned in the verification sweep, the four-step's natural
class in place pays a plane copy). Cold creates: 3 to 13 minutes per cell, 35
at 3145728 and 56 at 12582912 (the flat search over hundreds of chain
orderings and eight 2D children); a warm create replays from the store.

### K=1 INTERLEAVED — PRIME N, the prime cell's own raced method and inner (2026-09-19)

```
 N        N-1                 banked verdict                      ours (ns)    MKL (ns)   vs MKL
──────────────────────────────────────────────────────────────────────────────────────────────────
 31       2.3.5               RADER     il2p 3.10                        95          134   1.40 / 1.75
 131      2.5.13              RADER     il2p 13.10                      379         1066   2.81 / 2.58
 257      2^8                 RADER     il2p 4.64                       686         2159   3.15 / 3.32
 521      2^3.5.13            RADER     il3p 8.5.13                    2023         4573   2.26 / 2.14
 1021     2^2.3.5.17          BLUESTEIN ZTURN-T 8.8.4.8               5211         6013   1.15 / 1.16
 2053     2^2.3^3.19          RADER     il3p 4.19.27                  16160        22006   1.36 / 1.44
 4001     2^5.5^3             RADER     ZTURN-T 8.5.5.5.4             15731        27663   1.76 / 1.66
 4099     2.3.683             BLUESTEIN ZTURN-T 8.8.8.8.4 @ 2048     48222        54510   1.13 / 1.16
 8191     2.3^2.5.7.13        BLUESTEIN ZTURN-T 8.8.8.8.4 @ 2048     51420        57630   1.12 / 1.17
 12289    2^12.3              RADER     ZTURN-T 8.3.8.4.4.4 @ 2048    50803       112664   2.22 / 2.28
 40961    2^13.5              RADER     ZTURN-T 8.5.8.4.8.4 @ 1024   219487       795296   3.62 / 3.73
 65537    2^16                RADER     ZTURN-T 4.4.4.4.4.8.8       376547      1815207   4.82 / 4.23
 131071   2.3.5.17.257        BLUESTEIN ZTURN-T 8.8.8.8.4.4.4 @ 2048 1780033     1899607   1.07 / 1.19
```

### K=1 INTERLEAVED — the flat DIT's radix pool reaches 17 and 19 (2026-09-19)

```
 N                      before                        after
 6545  = 5.7.11.17      0.27 / 0.42   prime cell      1.26 / 1.21   flat DIT 5.11.17.7
 12155 = 5.11.13.17     0.34 / 0.40   prime cell      1.02 / 1.20   flat DIT 13.17.11.5
```

### K=1 INTERLEAVED — every N from 2 to 2048 vs MKL, the gauntlet (2026-09-21)

```
 route    cells   <0.8   <1.0    p10    med    p90   gmean
 prime     1180     13    145   0.97   1.23   2.28    1.36
 chain3     346      2     34   1.00   1.29   1.70    1.29
 2p         256      0      6   1.18   1.54   2.23    1.58
 flat       240      2     23   1.00   1.27   1.70    1.27
 mono        22      0      1   1.16   1.65   2.34    1.61
 ztt          3      0      0   1.18   1.22   1.26    1.22
 ALL       2047     17    209   1.00   1.27   2.10    1.36
```

```
 size band     cells   median   <1.0   <0.8
 2..64             63     1.52      5      0
 65..256          192     1.53      6      1
 257..512         256     1.37     11      1
 513..1024        512     1.26     62      1
 1025..2048      1024     1.20    125     14
```

```
 family                                     cells   median   <1.0   what decides it
 composite with a prime >= 53 (prime cell)    878     1.23    109   no kernel above 47: whole-N Bluestein vs MKL's direct radix-p stage, whose cost climbs with p (parity from p ~ 53, 2x by 89)
 composite, prime cell BY RACE (primes <= 47)     7     1.24      2   the chain of large radices lost to whole-N Bluestein in its own cell's race (43.47, 43.43, 2.43): a chain's cost is the sum of its radices', the convolution's is flat
 composite whose largest prime is 29..47      293     1.31     12   kernels at every IL kind since 2026-09-21; the direct conjugate-pair form beats MKL's radix-p stage 1.45-1.63x where one large stage suffices
 prime, Bluestein banked                      189     1.15     32   Rader's inner N-1 is not a buildable length
 prime, Rader banked                          107     1.81      2   37 and 41 among them: Rader over a smooth N-1 beat the direct radix-37/41 solo kernel in the race
 prime, solo kernel                            14     1.77      1   2..47, where the solo kernel won its race
 chain3                                       346     1.29     34   cost per point and pass tracks the LARGEST radix in the chain; 13 is the one radix where the direct form trails MKL (0.92x); the route's two-speed readings were the SMT sibling (see the bench finding)
 flat (incl. the 2-led chains)                240     1.27     23   a radix-2 leaf when N/2 is odd; the tiny 2 x prime cells are solos now
 pow2 32..512                                   5     0.98      3   engine at parity with MKL inside the race; the door's bound K=1 fast path (2026-09-21) returned 2-3 ns of the 4-5 ns fixed cost per call
```

### K=1 INTERLEAVED — the cells 2..512 IN PLACE, raced in place (2026-09-21)

```
 route    cells   <0.8   <1.0    p10    med    p90   gmean   ours ip/oop   MKL ip/oop
 prime      269     36     57   0.73   1.25   2.62   1.38       0.99          1.00
 2p         126      0      7   1.15   1.47   2.17   1.53       1.00          1.00
 chain3      78      0      1   1.22   1.38   2.11   1.45       0.99          1.00
 flat        22      2      7   0.89   1.11   1.48   1.14       1.00          1.00
 mono        16      1      4   0.82   1.26   1.73   1.22       1.00          0.98
 ALL        511     39     76   0.85   1.33   2.35   1.41       1.00          1.00
```

### K=1 INTERLEAVED — the cells 2..1024 IN PLACE vs MKL in place, raced in place (2026-09-25)

Every N from 2 to 1024, in place on both sides, one thread, the gauntlet's cell protocol
(`gauntlet/results/ip_2_2048_2026-09-25/`, 1,023 cells; the calibrate was stopped at 1024).
The in-place cell races its own row (`place=ip`), every arm executed in place. The
out-of-place column is the 2026-09-23 record on the same cells; `ip/oop` is each engine's
in-place time over its out-of-place time.

```
 route    cells   <0.8   <1.0    p10    med    p90   gmean   ours ip/oop   MKL ip/oop
 prime      490      1     42   1.06   1.27   2.62    1.49        1.00         1.00
 2p         243      0      5   1.27   2.12   3.21    1.99        1.00         1.00
 chain3     179      0      3   1.18   1.44   2.20    1.52        0.96         1.00
 flat        91      1      6   1.06   1.82   2.42    1.72        0.97         1.00
 mono        19      1      2   0.94   1.59   2.40    1.53        1.00         0.98
 ztt          1      0      0   1.08   1.08   1.08    1.08        1.00         0.90
 ALL       1023      3     58   1.12   1.48   2.76    1.63        1.00         1.00
```

```
 size band     cells   in place   out of place   <1.0   <0.8   best
 2..16            15       1.37           1.39      3      2   2.89x (N=2)
 17..64           48       1.48           1.56      5      0   4.15x (N=61)
 65..256         192       1.79           1.64      3      0   6.99x (N=89)
 257..512        256       1.52           1.49      5      0   4.18x (N=508)
 513..1024       512       1.37           1.32     42      1   3.94x (N=894)
 ALL 2..1024    1023       1.48           1.46     58      3   6.99x (N=89)
```

Placement is free for both engines at these sizes (every `ip/oop` at 1.00). The lead is
the out-of-place lead: 1.48x against 1.46x on the same cells. The only in-place losses
beyond noise are about 20 small cells (14, 18, 21, 22, 26, ...) where the mono route has
an in-place form for its first kernel form only, so the race falls to flat or the pair
route, tens of nanoseconds each. Roundtrip error at most 2.7e-15.

## 2. vs MKL — 2D C2C

```
 N1×N2     dag/MKL   order
──────────────────────────────────
 64×64     ~1.6×*    scrambled
 128×128    1.41×    scrambled
 256×256    1.26×    scrambled
 512×512    1.29×    scrambled
──────────────────────────────────
 median    ~1.35×    (4/4 win)
```

### K=1 INTERLEAVED — every N from 2049 to 4096 vs MKL (2026-09-22)

```
 route    cells   <0.8   <1.0    p10    med    p90   gmean
 prime     1538     34    259   0.96   1.15   1.79    1.24
 chain3     286      1     22   1.01   1.27   1.74    1.30
 flat       198     10     38   0.86   1.17   1.58    1.18
 ztt         22      0      0   1.45   1.59   1.83    1.62
 2p           4      0      0   1.05   1.28   1.67    1.30
 ALL       2048     45    319   0.96   1.16   1.76    1.24
```

```
 size band     cells   median   <1.0   <0.8
 2049..2560       512     1.07    182     22
 2561..3072       512     1.31     39      6
 3073..3584       512     1.15     51      8
 3585..4096       512     1.14     47      9
```

```
 family                                          cells   median   <1.0   what decides it
 composite with a prime >= 53 (whole-N Bluestein)  1279     1.15    221   no kernel above 47; M = the next pow2 >= 2N-1 is 8192 for the whole range, 3.2-4.0x N below 2560 -- the weak band
 chain3                                           286     1.27     22   the raced chains keep their margin above 2048
 prime N, Bluestein banked                        214     1.12     38   Rader's inner N-1 not buildable
 flat                                             198     1.17     38   up to 10 stages; the 7^3 cells (2744, 3430) trail MKL
 prime N, Rader banked                             41     1.66      0
 2^a.odd in ZTURN-T's odd band (ZTT_ODD)           21     1.60      0   the staged odd-radix ZTURN-T, 1.45-1.83x
 pair                                               4     1.28      0
 composite, prime cell by race (primes <= 47)       4     1.45      0
 pow2 (ZTURN-T)                                     1     1.08      0   the control cell
```

### 2D C2C — vs MKL at T=8

```
 N1×N2     dag-T8 (ns)  MKL-T8 (ns)  dag/MKL   dag self-scale ST->T8
──────────────────────────────────────────────────────────────────
 64×64           5,641       48,751   8.64×     0.86× (overhead)
 128×128        23,996       87,069   3.63×     ~1.0×
 256×256        70,210      214,597   3.06×     1.88×
 512×512       500,200    1,307,575   2.61×     1.57×
──────────────────────────────────────────────────────────────────
 median                              ~3.34×     (4/4 win)
```

### 2D C2C — the NATIVE INTERLEAVED tier vs MKL CCE (standing as of 2026-09-15)

```
 N1×N2      O-NATIVE (ns)  MKL-CCE (ns)  vs MKL-CCE   rows
─────────────────────────────────────────────────────────────────
 128×128          19,849        31,538      1.59×      pairs
 256×256          85,603       130,823      1.53×      pairs
 512×512         447,463       927,763      2.07×     pairs
 1024×1024     2,206,587     4,809,862      2.18×     ZTURN-T
 16×4096          90,763       135,127      1.49×     ZTURN-T
 32×1024          40,002        69,593      1.74×     ZTURN-T
 64×256           17,955        32,263      1.80×     pairs
 4096×64         646,288       904,375      1.40×      pairs
 8192×64       1,650,375     2,066,875      1.25×*     pairs
 16384×64      3,704,962     5,062,325      1.37×      pairs
 32768×64      9,140,738    15,197,088      1.66×      pairs
─────────────────────────────────────────────────────────────────
                                    11/11 win, median ~1.59×
```

### 2D C2C — the native tier MULTITHREADED (2026-08-27)

```
 N1×N2       fwd      bwd      raced verdict
──────────────────────────────────────────────
 256×256    1.02×    1.00×    serial (wl=N1: one band, no MT axis —
                              wl re-race at T is a sweep item)
 512×512    4.04×    3.93×    threaded (4 bands, 4 band-workers)
 1024×1024  7.25×    4.89×    threaded
 4096×64    5.74×    5.03×    threaded
 8192×64    7.73×    7.60×    threaded
 64×1024    2.14×    1.93×    threaded (strip+slab shape)
```

### 2D C2C — every power-of-two plane up to 4M points, the pow2 grid vs MKL DFTI 2D (2026-09-23)

Every plane N1 × N2 with both sides a power of two from 2 to 8,192 and at most 2^22
points: 159 planes, complex-to-complex, interleaved, natural order, out of place, K=1,
single thread, through the front door on a scratch store (every plane raced and banked,
then benched: the gauntlet's 2D contract). Speedup = MKL time / ours, the worse of the
two engine orders. The record is `gauntlet/results/gauntlet_2d-pow2grid7/`.

```
 plane size          planes   median   at/above parity   best
──────────────────────────────────────────────────────────────────────
 up to 256 points        28    4.80×        96%          12.84× (4×2)
 257..4,096              38    1.63×        82%           4.78× (2×256)
 4,097..65,536           48    1.38×        98%           2.56× (2×4096)
 65,537..4M              45    1.22×        96%           1.90× (8192×512)
──────────────────────────────────────────────────────────────────────
 all                    159    1.41×        93%          12.84× (4×2)
```

Routes the planner served: the column chain with the per-row child (53), with the rows
batched through one kernel call (8) or through the row child's two stages batched (19);
the skewed column pass (29, plus 12 and 11 with the batched rows); the turn route for the
tall narrow planes (27). Below parity: 128×16 (0.76), 32×64 (0.79), 16×128 (0.90), 64×32
(0.92), and seven planes at 0.93–0.99 within a run-to-run swing (16×16, 32×16, 32×32,
16×64, 128×256, 512×2048, 4096×128).

### 2D C2C at T=8 — the tile, the blocks, the skewed pass and the turn vs MKL at T=8 (2026-10-30)

At 8 threads the column pass has four methods beside the strips:
- **tile:** the first column stage across the plane, then each first-stage sub-problem on one worker;
- **blocks:** the column chain walked in blocks;
- **skewed pass:** the plane with few rows, threaded on groups of 16 columns;
- **turn:** the plane with few columns, turned so its columns become rows.

MKL's threaded 2D runs the rows and then the columns on every shape.

392 planes: every plane with an 8-thread plan banked in the 14900KF store whose plan is one of the four
methods (the planes of the 2D threading studies, leaning towards tall planes and planes with few rows).
Complex-to-complex, interleaved, natural order, out of place, K=1, both libraries at 8 threads. Speedup =
MKL time / ours, the geometric mean of the two engine orders. The record is
`gauntlet/results/mt8_2d_methods_planner_2026-10-30/`; the estimate's plans on the same planes are in
[`estimate_performance.md`](estimate_performance.md).

```
 method         planes   geomean   median   at/above parity
─────────────────────────────────────────────────────────────
 tile              252     1.34×    1.32×        80%
 blocks             80     1.30×    1.17×        71%
 skewed pass        32     1.37×    1.31×        94%
 turn               28     3.03×    3.14×       100%
─────────────────────────────────────────────────────────────
 all four          392     1.41×    1.33×        81%
```

By the plane's bytes (16·N1·N2) against the caches (L2 2 MiB, L3 36 MiB), geomean (planes):

```
 method         L2            L3            past L3
───────────────────────────────────────────────────────
 tile           1.39× (136)   1.30× (110)   0.99× (6)
 blocks         1.39× (50)    1.17× (29)    0.87× (1)
 skewed pass    1.40× (28)    0.91× (2)     1.47× (2)
 turn           3.13× (27)    1.31× (1)     –
```

### 3D C2C — the NATIVE INTERLEAVED tier vs MKL CCE (standing as of 2026-09-15)

```
 cell          SCRAMBLED T=1              NATURAL T=1               SCRAMBLED T=8            NATURAL T=8
               ours        MKL    ratio   ours        MKL    ratio  ours      MKL    ratio   ours      MKL    ratio
──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 16³             6,463     7,099  1.10~     7,119     7,273  1.02~    4,251    3,026  0.71     3,086    3,197  1.04~
 32³            51,580    62,587  1.21     67,115    64,095  0.96    20,857   13,620  0.65    17,920   14,020  0.78~
 64³           512,775   773,225  1.51    732,362   833,963  1.14~   76,450  110,662  1.45~   94,687  114,650  1.21~
 128³        6,404,700 9,679,712  1.51  7,178,363 11,625,088 1.62 1,058,363 1,416,163 1.34 1,503,938 1,606,863 1.07~
 32×16×64       46,313    50,956  1.10     59,495    51,962  0.87    22,515   14,770  0.66    15,095   17,675  1.17~
 64×128×32     551,712   784,125  1.42    754,975   873,313  1.16~   76,113  111,013  1.46~  119,525  145,450  1.22~
 256×64×16     618,525   691,013  1.12~   724,700   706,163  0.97~  146,687  108,037  0.74~  109,138  107,800  0.99~
 27×9×15         8,693     9,090  1.05~     9,261     9,118  0.98~    5,282    5,819  1.10~    4,659    6,635  1.42
 36×20×28       33,499    60,281  1.80     34,423    59,174  1.72    20,422   17,035  0.83    10,199   19,236  1.89
 45³           188,238   273,976  1.46    230,914   269,348  1.17~   38,386   43,386  1.13~   37,895   47,919  1.26
 81×27×27      127,694   170,148  1.33    142,282   170,112  1.20~   33,124   32,615  0.98~   23,848   34,888  1.46
 16×16×4096  2,864,400 3,726,400  1.30  3,681,000 3,649,475  0.99~  333,563  449,512  1.35~  517,000  527,112  1.02~
 8×16×12288  4,395,350 7,356,538  1.67  4,907,763 7,489,638  1.53   636,350  896,312  1.41~  866,687 1,016,262 1.17~
 32×32×4096 13,603,162 18,541,325 1.36 15,484,150 18,167,375 1.17 4,916,088 4,963,975 1.01~ 5,036,162 5,212,275 1.03~
──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 T=1: scrambled 14/14 (10 outside the spread); natural 4 win, 8 tie, 2 loss
      (32³, 32×16×64: small cubes where MKL's natural output is cheap).
 T=8: MKL's arm spreads 50–770% at most cells (ours as wide at some); the
      natural class wins or ties at 14/14; the scrambled class loses the
      four small cells (16³, 32³, 32×16×64, 36×20×28) — the two-phase
      fork-join floor against MKL's one parallel region — and wins or ties
      the rest.
```

```
 cell         SCRAMBLED: serial      MT   speedup  verdict     | NATURAL: cycle    strip    gain   verdict
────────────────────────────────────────────────────────────────────────────────────────────────────────────
 16³               5,422      4,589   1.2×  plane/flat   |          5,411     4,476   1.21×  plane/child/strip
 32³              48,109     21,998   2.2×  plane/flat   |         16,433        —      —    plane/flat (cycle)
 64³             445,698     79,119   5.6×  plane/flat   |        122,056   103,400   1.18×  plane/child/strip
 128³          4,950,267    599,433   8.3×  band/child   |      1,011,767   883,867   1.15×  plane/flat/strip
 32×16×64         42,897     19,117   2.2×  band/child   |         22,421    18,047   1.24×  plane/flat/strip
 64×128×32       466,626     76,728   6.1×  band/child   |        116,982   128,200     —    plane/flat (cycle)
 256×64×16       536,168    138,811   3.9×  plane/child  |        145,823   115,930   1.26×  plane/flat/strip
 27×9×15           7,107      4,651   1.5×  plane/flat   |          5,070     4,046   1.25×  plane/child/strip
 36×20×28         34,066     18,563   1.8×  band/child   |         16,463    10,026   1.64×  plane/child/strip
 45³             160,273     40,234   4.0×  plane/child  |         51,017    37,934   1.35×  plane/child/strip
 81×27×27        113,915     28,342   4.0×  band/child   |         48,646    31,458   1.55×  plane/flat/strip
 16×16×4096    2,217,756    306,711   7.2×  plane/flat   |        420,500        —      —    plane/child (cycle)
 8×16×12288    3,286,267    431,700   7.6×  plane/child  |        516,225        —      —    plane/flat (cycle)
 32×32×4096   11,396,650  3,345,450   3.4×  plane/flat   |      5,055,800 3,066,350   1.65×  plane/flat/strip
────────────────────────────────────────────────────────────────────────────────────────────────────────────
 The strip form won the natural threaded race at 10 of 14 cells, on two
 quiet runs: the strips give every worker independent in-scratch work with
 no cold scattered plane writes. Strip width matters at the long cells
 (one page visit per plane per strip): the arm times fall to 256–512
 columns; the pool runs 8..1024 under the L2 budget.
```

### 3D C2C — every power-of-two volume up to 4M points, the pow2 grid vs MKL DFTI 3D (2026-09-24)

Every volume N1 × N2 × N3 with each side a power of two from 2 to 8,192 and at most 2^22
points: 1,288 volumes, complex-to-complex, interleaved, natural order, out of place, K=1,
single thread, through the front door on a scratch store (every volume raced and banked,
then benched: the gauntlet's 3D contract, built this day). Speedup = MKL time / ours, the
worse of the two engine orders. The run took two hours; nothing was refused. The record is
`gauntlet/results/3d-pow2_2026-09-24/`.

```
 volume              volumes   median   at/above parity
───────────────────────────────────────────────────────
 up to 4,096 points      220    4.54×        99%
 4,097..65,536           337    1.94×        99%
 65,537..1M              478    1.38×        98%
 1M..4M                  253    1.26×        99%
───────────────────────────────────────────────────────
 all                   1,288    1.55×        98%      (gmean 1.87×, p10 1.12×, p90 4.53×)
```

The tall volumes, N1 from 256 to 8,192 over 2 to 16 lanes, are among the best cells:
36 of them, median 5.57×, none below 3.6×. The 20 volumes below parity are 2×2×2
(0.66), the tiny cubes within a swing of parity, and one class: a short first axis
(N1 = 4 or 8) over a tall plane (N2 ≥ 1,024, N3 ≤ 64), 8×2048×32 at 0.78 and 4×2048×32
at 0.83, the rest at 0.92–0.99. Decomposed against the 2D record, the per-plane
transforms cost the same as MKL's; the deficit is the first-axis sweep of the volume,
which streams at 56 GB/s where the machine copies at 81 and MKL's sweep runs at the
non-temporal store rate of about 90. A fused slab form (first and second axis per
cache-resident strip of lanes) was prototyped and refuted: at 4 to 8 lanes the narrow
column passes cost more than the residency saves.

### 2D and 3D, a prime above 47 on a column axis — the RADER COLUMN STAGE vs MKL, with the 1D real leaf (2026-10-14)

The Rader stage at stage 0 of a column chain (phase A1): a prime above the kernel pool served as a vectorized Rader
convolution over the plane's lanes, the inner chain of p-1 from the column pool. The
column chain is PINNED here (`VFFT_IL2D_CHAIN`): phase A1 gives the planner no Rader
candidates yet, so the cell's other verdicts race and the chain is named. The 1D real
cells run through the planner as it stands: the leaf in the zr2c child at N/2. Every
cell raced COLD on a fresh scratch store (nothing replays the shipped wisdom); the
canonical bench, one isolated cell per process, pinned core 2 at HIGH priority, pace
and cool 300 ms, both engine orders; the row shows the order with the LOWER ratio. MKL
3D c2c is its interleaved path (its split-layout path lands within 1-10% of it). The
record: `docs/research/field_trial/gapfill/race_rader/` (CSV per group, `race.log`).

```
 cell        chain       ours ns     MKL ns  ratio   route      error
 2D c2c, natural, out of place (the column chain pinned)
 524x64      131.4        98,597    662,036   6.71   chain+rb2  7.1e-16
 262x128     131.2       101,869    652,853   6.41   chain      1.3e-15
 1048x64     131.8       217,286  1,334,403   6.14   chain+rb2  8.5e-16
 2101x16     191.11      120,776    388,392   3.22   chain+rb2  8.9e-16
 131x256     131          90,119    283,354   3.14   chain      8.2e-16
 53x512      53           66,059     74,622   1.13   chain      1.4e-15
 3D c2c, natural, out of place (axis 0 pinned; MKL's interleaved path, its split path within 1-10%)
 524x16x16   131.4       446,157  2,741,743   6.15   natural    1.2e-15
 131x131x4   131         368,141  1,150,097   3.12   natural    1.8e-15
 53x53x16    53          171,952    490,336   2.85   natural    1.3e-15
 107x107x8   107         877,171  1,148,671   1.31   natural    1.8e-15
 1D r2c / c2r (the planner's own pick: the leaf through the zr2c child)
 r2c 1048                  1,818      9,974   5.49   -          6.6e-16
 c2r 1048                  1,818      9,764   5.37   -          1.6e-15
 r2c 2096                  3,271     20,110   6.15   -          8.7e-16
 c2r 2096                  3,284     19,685   5.99   -          1.8e-15
 r2c 4202                  8,740     23,248   2.66   -          7.9e-16
 c2r 4202                  8,825     23,656   2.68   -          1.8e-15
 r2c 262                     408      1,006   2.46   -          6.4e-16
 c2r 262                     390      1,029   2.64   -          1.3e-15
 r2c 4552                 13,526     23,348   1.73   -          6.9e-16
 c2r 4552                 13,791     23,875   1.73   -          1.6e-15
 r2c 2354                  7,151     12,053   1.69   -          5.6e-16
 c2r 2354                  7,393     12,267   1.66   -          1.4e-15
 2D r2c / c2r, natural, out of place (the column chain pinned)
 r2c 524x64  131.4        59,726    351,025   5.88   chain      8.0e-16
 c2r 524x64  131.4        58,127    344,796   5.93   chain      1.9e-15
 r2c 1048x32 131.8        71,953    366,653   5.10   chain      8.9e-16
 c2r 1048x32 131.8        60,771    360,746   5.94   chain      1.8e-15
 r2c 131x256 131          51,269    154,128   3.01   chain      1.0e-15
 c2r 131x256 131          50,251    158,955   3.16   chain      2.0e-15
 r2c 2101x16 191.11       79,988    233,712   2.92   chain      8.2e-16
 c2r 2101x16 191.11       76,338    236,803   3.10   chain      2.2e-15
 r2c 53x512  53           36,546     47,303   1.29   chain      1.4e-15
 c2r 53x512  53           35,145     52,678   1.50   chain      2.9e-15
 3D r2c / c2r, natural, out of place (axis 0 pinned)
 r2c 524x16x16 131.4       251,445  1,580,393   6.29   child      8.3e-16
 c2r 524x16x16 131.4       236,631  1,555,517   6.57   band       2.1e-15
 r2c 53x53x16 53          121,198    307,807   2.54   child      1.2e-15
 c2r 53x53x16 53          127,057    321,678   2.53   child      3.0e-15
 r2c 131x131x4 131         430,969    949,383   2.20   child      1.2e-15
 c2r 131x131x4 131         425,422    948,224   2.23   child      2.7e-15
```

The win is the width the prime is vectorized over: 131 or 191 over four to eight
digits reads 3x to 7x in every rank and transform, 53 alone over the lanes 1.1x to
1.5x, and a nested inner leaf (107, the 4552 and 2354 real cells) 1.3x to 1.7x, the
1D class sweep's pattern. Accuracy 6e-16 to 3e-15 at every cell.

**The planner's own pick (phase A2, the same day).** The same cells with NO pin: the
planner enumerates the Rader chain, races the engine's inner chain and window width on
the column pass, races the chain against Bluestein (and the turned pass at a prime
column), banks the verdict on the row and replays it. Every cell raced cold on a fresh
scratch store again, the same protocol. The record:
`docs/research/field_trial/gapfill/race_rader_a2/`.

```
 cell            ours ns     MKL ns  ratio   route      error
 2D c2c, natural, out of place
 524x64           96,676    662,320   6.85   chain+rb2  7.1e-16
 262x128          98,066    655,103   6.68   chain+rb2  1.3e-15
 1048x64         213,917  1,336,941   6.25   chain      8.4e-16
 2101x16         120,854    390,547   3.23   chain+rb2  8.9e-16
 131x256          85,414    283,253   3.32   chain      8.2e-16
 53x512           70,585     74,647   1.06   chain      1.3e-15
 3D c2c, natural, out of place (MKL's interleaved path)
 524x16x16       445,364  2,740,500   6.15   natural    1.2e-15
 131x131x4       362,003  1,150,086   3.18   natural    1.8e-15
 53x53x16        171,166    490,836   2.87   natural    1.3e-15
 107x107x8       889,224  1,148,357   1.29   natural    2.0e-15
 2D r2c / c2r, natural, out of place
 r2c 524x64       57,953    351,286   6.06   chain      8.0e-16
 c2r 524x64       57,362    345,155   6.02   chain      1.9e-15
 r2c 1048x32      68,402    366,929   5.36   chain      8.9e-16
 c2r 1048x32      57,276    360,170   6.29   chain      1.8e-15
 r2c 131x256      49,446    154,519   3.12   chain      1.0e-15
 c2r 131x256      48,525    158,887   3.27   chain      2.0e-15
 r2c 2101x16      78,198    233,116   2.98   chain      8.2e-16
 c2r 2101x16      72,365    236,710   3.27   chain      2.2e-15
 r2c 53x512       38,944     47,324   1.22   chain      1.4e-15
 c2r 53x512       34,869     52,416   1.50   chain      3.1e-15
 3D r2c / c2r, natural, out of place
 r2c 524x16x16   298,231  1,632,931   5.47   child      8.3e-16
 c2r 524x16x16   264,028  1,561,338   5.91   band       2.1e-15
 r2c 53x53x16    123,264    308,135   2.50   child      1.2e-15
 c2r 53x53x16    121,437    320,082   2.64   child      3.0e-15
 r2c 131x131x4   418,040    950,048   2.27   child      1.2e-15
 c2r 131x131x4   420,941    948,602   2.25   child      2.7e-15
```

The planner's pick is the Rader chain at every cell, and its numbers sit on the pinned
ones or a few percent above them (the raced inner and width): the 2D c2c cells 6.9x,
6.7x, 6.3x, 3.2x, 3.3x and 1.1x. The one cell below its pinned number, 3D r2c
524x16x16 at 5.5x, is the first engine order's run alone (the second order read 6.1x,
the pinned run 6.3x): the run's spread, not a different pick.

**Eight threads, both sides (the same day).** The planner's own pick at T = 8 against
MKL at eight threads, the bench's threaded protocol (two-team hygiene per sample, no
pace inside a sample, nine rounds), every cell cold on a fresh scratch store, the cells
large enough for the threaded forms to pay; the threaded passes per timed execute are
the library's own engagement count. The record:
`docs/research/field_trial/gapfill/race_rader_mt/`.

```
 cell             ours ns     MKL ns  ratio   route               error
 1D c2c (the flat chain's threaded form)
 33616              37,841     54,853   1.45   flat                7.7e-16
 67072              55,448    117,145   2.11   flat                9.0e-16
 134464            109,271    196,793   1.80   flat                8.3e-16
 1D r2c / c2r (the leaf in the zr2c child; no threaded pass, see below)
 r2c 16768          27,415     18,595   0.68   -                   7.6e-16
 c2r 16768          28,868     19,400   0.67   -                   1.9e-15
 r2c 67072         138,134     65,107   0.47   -                   8.7e-16
 c2r 67072         126,439     66,488   0.53   -                   2.0e-15
 r2c 134144        263,762    113,821   0.43   -                   8.4e-16
 c2r 134144        305,772    140,569   0.46   -                   2.2e-15
 2D c2c, natural, out of place
 1048x256          153,250    738,613   4.82   chain               8.7e-16
 524x512           149,663    726,125   4.85   chain               9.1e-16
 131x1024           65,936    159,193   2.41   chain               9.8e-16
 2101x64           103,157    261,264   2.53   chain+rb            8.3e-16
 2D r2c / c2r, natural, out of place
 r2c 1048x256      111,636    470,714   4.22   chain               8.1e-16
 c2r 1048x256       88,536    390,564   4.41   chain               2.2e-15
 r2c 524x512       111,329    416,229   3.74   chain               7.7e-16
 c2r 524x512        86,043    375,443   4.36   chain               2.3e-15
 r2c 131x1024       42,590     97,200   2.28   chain               8.9e-16
 c2r 131x1024       36,593     89,448   2.44   chain               2.2e-15
 r2c 2101x64        91,993    268,741   2.92   chain               7.8e-16
 c2r 2101x64        65,897    156,862   2.38   chain               2.1e-15
 3D r2c / c2r, natural, out of place
 r2c 131x32x32      48,997    100,910   2.06   plane+child         7.1e-16
 c2r 131x32x32      39,734     99,293   2.50   plane+child         2.0e-15
 r2c 524x16x16      80,217    281,562   3.51   plane+child+strips  8.3e-16
 c2r 524x16x16      59,345    219,328   3.70   plane+band          2.1e-15
 r2c 131x131x8      92,976    222,948   2.40   plane+child         1.1e-15
 c2r 131x131x8      91,459    214,238   2.34   plane+child+strips  3.0e-15
```

Threaded, the column cells hold 2.3x to 4.9x and the 1D complex cells 1.5x to 2.1x.
The 1D real cells lose at eight threads, 0.43x to 0.68x: the even-length real engine
creates its complex child single-threaded, so the leaf's threaded form never runs
inside a 1D real plan, and the fold's own threaded arm lost its race at these lengths;
MKL threads its real transform. A gap, reported (the Rader regression prints it). The
3D c2c cells at eight threads are not quoted: in this protocol every arm, the memcpy
control included, read a spread of 30 to 1100 percent, and MKL's threaded 3D path ran
two to four times slower than its serial one; the one-thread numbers above stand for
them.

## 3. vs MKL — 1D R2C / C2R

### K=1 INTERLEAVED r2c and c2r — every N from 2 to 2048 vs MKL, the gauntlet (2026-09-30)

Out of place, natural order, one thread, MKL DFTI in its CCE home layout; the ratio is
MKL / ours, the worse of the two order flips. Runs `real_2_2048_r2c_2026-09-30` and
`real_2_2048_c2r_2026-09-30`; every cell served by the engine the real door raced and
banked (the mono, the pair, zr2c, ZTT-r, or the odd routes). Supersedes the 2026-08
tables that stood here: the split-layout batch cells (r2c median 0.79x, c2r 0.55-0.92x
at one thread), the seven-cell zr2c table (r2c 1.01-1.40x, c2r 0.66-1.30x out of place)
and the seven-cell odd/prime table.

```
 r2c engine      cells   <0.8   <1.0    p10    med    p90   gmean
 mono              21      1      3   0.99   1.64   2.56    1.66
 pair              12      0      2   0.92   1.43   1.67    1.33
 zr2c             990      6     55   1.11   1.46   2.80    1.62
 ZTT-r             14      0      0   1.50   1.75   1.81    1.68
 odd route       1010     24    154   0.93   1.22   2.68    1.44
 ALL             2047     31    214   0.99   1.38   2.72    1.53
```

```
 c2r engine      cells   <0.8   <1.0    p10    med    p90   gmean
 mono              19      0      1   1.29   1.77   2.52    1.81
 pair              14      0      0   1.34   1.52   1.79    1.50
 zr2c             988      6     65   1.06   1.41   2.46    1.54
 ZTT-r             15      0      1   1.09   1.56   1.64    1.42
 odd route       1010     23    155   0.93   1.25   2.53    1.44
 ALL             2046     29    222   0.98   1.35   2.50    1.49
```

```
 size band        r2c cells  median   <1.0  |  c2r cells  median   <1.0
 2..16                   15    1.80      1  |         14    1.88      0
 17..64                  48    1.26      9  |         48    1.35     13
 65..256                192    1.66      3  |        192    1.68      8
 257..512               256    1.66     11  |        256    1.58     18
 513..1024              512    1.44     58  |        512    1.38     50
 1025..2048            1024    1.25    132  |       1024    1.25    133
```

```
 class              r2c cells  median   <1.0  |  c2r cells  median   <1.0
 pow2                      11    1.26      0  |         10    1.25      1
 2^a*odd (a >= 3)         247    1.56      8  |        247    1.46      9
 even composite           766    1.45     50  |        766    1.40     56
 odd composite            715    1.23    118  |        715    1.27    122
 prime                    308    1.19     38  |        308    1.20     34
```

Both directions pooled: 4093 cells, median 1.37x, geometric mean 1.51x, 436 below parity, 60 below 0.8x.
The worst r2c cells are composites carrying a prime factor above 100: 749 (0.62), 909 (0.63), 1130 (0.63), 1057 (0.63), 579 (0.65), 1028 (0.66), 1031 (0.67), 1135 (0.68).
The worst c2r cells mix those with smooth odd composites (945, 1365, 1375): 1043 (0.56), 1375 (0.62), 1063 (0.63), 1057 (0.65), 1950 (0.65), 1365 (0.69), 945 (0.70), 1109 (0.71).
N = 2 c2r is refused (no engine builds it). The control cell drifted during both runs
(r2c 0.86..1.21, c2r 1.25..1.58): the class and band medians hold, a single cell may be off.
In place was not raced in these runs.

### K=1 INTERLEAVED r2c and c2r — odd N on the real flat DIT, the 324 smooth odd cells to 2047 vs MKL (2026-10-01)

Out of place, natural order, one thread, MKL DFTI in its CCE home layout; the ratio is
MKL / ours, the worse of the two order flips. The cells are every odd composite N <= 2047
whose prime factors are at most 47: the cells the real flat DIT (`il/real/zrf.h`) has a
chain for. Runs `zrf2_odd_r2c_2026-10-01` and `zrf2_odd_c2r_2026-10-01`, the engine with
its Hermitian last stage (the order sweep gone); each cell is served by the engine the odd
real race banked for it. `09-30` is the same cell with the sweep (runs `zrf_odd_*_2026-09-30`),
`before` the same cell in the 2..2048 runs, where the odd routes or the mono served it.

```
 r2c engine      cells   <0.8   <1.0    p10    med    p90   gmean
 flat DIT          312      0      0   1.60   3.89   4.95    3.21
 mono                2      0      1   0.97   1.40   1.83    1.33
 odd route          10      0      0   2.46   3.67   4.00    3.15
 ALL               324      0      1   1.60   3.85   4.94    3.19
 09-30             324      0      1   1.48   3.44   4.42    2.86
 before            324     10     58   0.90   1.88   3.37    1.77
```

```
 c2r engine      cells   <0.8   <1.0    p10    med    p90   gmean
 flat DIT          317      0      0   1.76   4.43   5.66    3.63
 mono                2      0      0   1.15   1.51   1.88    1.47
 odd route           5      0      0   3.43   3.63   4.30    3.76
 ALL               324      0      0   1.76   4.39   5.65    3.61
 09-30             324      0      1   1.52   3.74   4.68    3.02
 before            324     16     70   0.86   1.86   2.91    1.70
```

```
 size band        r2c cells  median  09-30  before  |  c2r cells  median  09-30  before
 9..64                   14    1.34   1.16    1.03  |         14    1.48   1.14    0.98
 65..256                 52    2.60   2.56    1.61  |         52    3.28   2.49    1.84
 257..512                51    3.76   3.46    2.31  |         51    4.43   3.66    2.15
 513..1024               83    4.23   3.83    1.90  |         83    4.83   3.99    1.83
 1025..2048             124    4.22   3.85    1.86  |        124    4.70   4.13    1.90
```

Against the 09-30 runs our own time on the same cells is 1.13x (r2c) and 1.19x (c2r) at the median: the sweep's pass.
The weakest cells: r2c 15 (0.97), 49 (1.09), 39 (1.20), 21 (1.21), 33 (1.22), 125 (1.25); c2r 147 (1.13), 15 (1.15), 25 (1.21), 125 (1.27), 39 (1.27), 65 (1.28).
r2c: control cell 10 readings, 1.189..1.195.
c2r: control cell 10 readings, 1.259..1.283.

With these cells replaced, the 2..2048 contract above reads:

```
 class              r2c cells  median   <1.0  |  c2r cells  median   <1.0
 pow2                      11    1.26      0  |         10    1.25      1
 2^a*odd (a >= 3)         247    1.56      8  |        247    1.46      9
 even composite           766    1.45     50  |        766    1.40     56
 odd composite            715    1.72     61  |        715    1.82     52
 prime                    308    1.19     38  |        308    1.20     34
 ALL                     2047    1.46    157  |       2046    1.44    152
```

Both directions pooled: 4093 cells, median 1.45x, geometric mean 1.68x, 309 below parity, 34 below 0.8x.
The odd cells left to the odd routes are the primes and the composites carrying a prime
factor above 47. In place serves the same engine (one pipeline in both placements); it
was not raced in these runs.

### K=1 INTERLEAVED r2c and c2r — large odd N on the real flat DIT, T=1 and T=8 vs MKL (2026-10-01)

Out of place, natural order, MKL DFTI in its CCE home layout; the ratio is MKL / ours, the
worse of the two order flips. Nineteen odd cells whose factors are 3, 5 and 7, from 3375 to
4782969, every one served by the real flat DIT (`il/real/zrf.h`) with its Hermitian last
stage: at one thread the serial plan (runs `zrf2_big_{r2c,c2r}_2026-10-01`), at eight threads
the plan the odd real race banked on the threaded row (`nthreads=8`; runs
`zrf2_big_{r2c,c2r}_mt8_2026-10-01`), MKL at eight threads too. `scale` = the same library's
one-thread time over its eight-thread time; `eng` = threaded executes counted in the timed
arm; `09-30` = the same cell and thread count with the order sweep (runs `zrf_big_*`).

```
 r2c        N   T=1 ours us   MKL us     x  09-30  |  T=8 ours us  MKL@8 us     x  09-30   eng  scale  MKL scale  plan at T=8
       3375          3.1      6.1  1.99   1.68  |          3.6       6.1  1.69   1.45     0   0.85x      1.00x  9.3.5.5.5
       6561          7.0     14.5  2.08   1.75  |          7.3      14.4  1.98   1.53     0   0.96x      1.01x  9.9.9.9 w1024
      10125         11.1     22.3  2.01   1.70  |         11.7      22.3  1.91   1.79  3961   0.95x      1.00x  9.9.5.5.5 w256 FIRST
      16875         18.1     39.3  2.17   1.82  |         22.5      39.6  1.76   1.71     0   0.81x      0.99x  9.5.3.5.5.5 w1024
      30375         33.9     73.7  2.17   1.86  |         32.3      73.5  2.27   2.18  1348   1.05x      1.00x  9.5.3.9.5.5 w2048 FIRST
      50625         60.7    133.3  2.20   1.94  |         41.4     133.8  3.23   3.26  1039   1.46x      1.00x  9.5.5.3.3.5.5 w2048 LEVELS
      59049         73.3    163.5  2.23   1.88  |         48.3     163.6  3.39   3.60   681   1.52x      1.00x  9.9.3.3.9.9 w1024 FIRST
      78125        110.9    209.0  1.89   1.69  |         77.0     246.3  3.20   3.14   521   1.44x      0.85x  5.5.5.5.5.25 w1024 LEVELS
     117649        191.3    324.2  1.70   1.55  |         89.8     331.8  3.69   2.56   369   2.13x      0.98x  7.7.7.7.7.7 w2048 LEVELS
     151875        234.6    487.5  2.08   1.87  |         85.0     521.8  6.14   6.05   271   2.76x      0.93x  9.9.3.5.5.5.5 w2048 FIRST
     177147        289.3    597.9  2.07   1.89  |        127.3     629.9  4.95   4.69   245   2.27x      0.95x  9.9.3.3.9.27 w2048 FIRST
     253125        423.6    956.5  2.26   2.10  |        145.5     974.3  6.70   5.57   161   2.91x      0.98x  9.5.5.5.15.15 w2048 LEVELS
     390625        697.3   1400.9  2.01   1.83  |        341.4    1450.4  4.25   3.81   111   2.04x      0.97x  5.5.5.5.5.5.5.5 w1024 LEVELS
     531441       1069.0   2255.2  2.11   2.09  |        351.7    2309.3  6.57   7.16    91   3.04x      0.98x  9.9.9.3.9.27 w2048 LEVELS
     759375       1723.0   3375.8  1.96   2.19  |        369.0    3567.3  9.67   7.50    91   4.67x      0.95x  9.9.5.5.5.5.3.5 w2048 LEVELS
    1265625       2776.9   7420.3  2.67   2.34  |        851.9    7298.0  8.57   9.71   100   3.26x      1.02x  9.5.5.5.5.5.9.5 w2048 LEVELS
    1594323       3999.3  11147.1  2.79   2.58  |       1151.2   11170.4  9.70   9.44    96   3.47x      1.00x  9.9.9.9.9.27 w512 LEVELS
    1953125       5935.4  13628.8  2.30   2.03  |       1494.3   13284.3  8.89   6.20    94   3.97x      1.03x  5.5.5.5.5.25.25 w1024 LEVELS
    4782969      15981.6  52413.2  3.28   3.03  |       4872.1   49973.4 10.26   9.38    91   3.28x      1.05x  9.9.9.9.3.9.27 w1024 LEVELS
```

```
 c2r        N   T=1 ours us   MKL us     x  09-30  |  T=8 ours us  MKL@8 us     x  09-30   eng  scale  MKL scale  plan at T=8
       3375          3.1      7.0  2.29   2.09  |          4.4       6.9  1.58   3.69 11857   0.70x      1.01x  5.9.3.5.5 w1024 FIRST
       6561          7.2     16.0  2.23   2.21  |          6.4      16.1  2.53   4.24  6104   1.13x      1.00x  9.9.9.3.3 w1024 FIRST
      10125         10.2     25.6  2.51   2.38  |          7.2      25.6  3.58   4.56  3979   1.42x      1.00x  9.5.5.9.5 w2048 FIRST
      16875         17.3     44.8  2.60   2.42  |         11.0      44.5  4.05   5.75  2407   1.57x      1.01x  9.5.3.5.5.5 w512 FIRST
      30375         31.8     83.8  2.63   2.16  |         16.4      83.7  5.11   4.79  1321   1.94x      1.00x  9.5.3.5.9.5 w1024 LEVELS
      50625         57.8    145.4  2.52   2.32  |         22.3     145.5  6.54   6.26  1021   2.60x      1.00x  9.5.5.5.9.5 w2048 LEVELS
      59049         73.9    179.5  2.43   2.35  |         25.3     180.7  7.14   7.12   681   2.92x      0.99x  9.9.3.3.9.9 w2048 FIRST
      78125        107.3    231.9  2.16   2.12  |         44.7     257.9  5.77   4.43   713   2.40x      0.90x  5.5.5.5.5.5.5 w2048 FIRST
     117649        173.2    360.4  2.08   2.02  |         72.8     368.0  5.05   4.94   341   2.38x      0.98x  7.7.7.7.7.7 w512 LEVELS
     151875        207.7    564.9  2.72   2.47  |         45.4     565.3 12.46   6.55   271   4.58x      1.00x  9.9.3.5.5.5.5 w2048 LEVELS
     177147        265.1    729.4  2.75   2.59  |         85.2     737.3  8.65   7.96   231   3.11x      0.99x  9.3.9.9.9.9 w2048 FIRST
     253125        379.5   1217.5  3.21   3.01  |        132.0    1241.3  9.40   9.48   179   2.88x      0.98x  9.5.5.5.5.5.9 w2048 LEVELS
     390625        636.5   1669.3  2.62      -  |        250.6    1716.6  6.85      -   111   2.54x      0.97x  5.5.5.5.5.5.5.5 w1024 LEVELS
     531441        825.4   2571.7  3.12      -  |        282.7    2603.8  9.21      -    91   2.92x      0.99x  9.9.9.9.9.9 w2048 LEVELS
     759375       1337.5   3901.4  2.92      -  |        244.2    3898.6 15.96      -    91   5.48x      1.00x  9.9.5.5.5.3.5.5 w2048 LEVELS
    1265625       3134.9   8173.0  2.61      -  |        679.7    7934.9 11.67      -    91   4.61x      1.03x  9.5.5.5.5.3.15.5 w2048 LEVELS
    1594323       6151.1  10597.6  1.72      -  |        822.7   10341.7 12.57      -    91   7.48x      1.02x  9.9.9.3.3.9.9.3 w2048 LEVELS
    1953125       6819.7  12912.1  1.89      -  |       1846.0   12689.8  6.87      -    91   3.69x      1.02x  5.5.5.5.5.5.5.5.5 w1024 LEVELS
    4782969      18794.0  51367.2  2.73      -  |       4962.9   48382.9  9.75      -    91   3.79x      1.06x  9.9.9.9.9.27.3 w2048 LEVELS
```

r2c: T=1 median 2.11x over 19 cells (min 1.70), T=8 median 4.25x over 19 cells (min 1.69); scaling from 50625 median 2.84x, best 4.67x; against 09-30 our time is 1.12x (T=1) and 1.04x (T=8) at the median.
c2r: T=1 median 2.60x over 19 cells (min 1.72), T=8 median 6.87x over 19 cells (min 1.58); scaling from 50625 median 3.02x, best 7.48x; against 09-30 our time is 1.06x (T=1) and 1.02x (T=8) at the median.
The threaded arms the race banked: r2c FIRST at 5 cells, LEVELS at 11 cells, serial at 3 cells; c2r FIRST at 7 cells, LEVELS at 12 cells.
r2c controls: T=1 4 readings, 1.193..1.195; T=8 2 readings, 1.165..1.213.
c2r controls: T=1 4 readings, 1.098..1.275; T=8 2 readings, 1.264..1.273.

The 09-30 column is blank where that run's results were not kept (the c2r cells above 390625 came from a rerun
whose directory was not retained). At 1594323 c2r, T=1, the two order flips read 4.1 and 6.2 ms and the
table carries the worse; the race timed the same plan at 4.8 ms.
MKL does not thread the odd real transform (its eight-thread time is its one-thread time
at every cell). The threaded forms (`il/real/zrf_mt.h`) are two arms raced per cell: FIRST
cuts the first level and runs the deeper levels on the caller beside its tiles; LEVELS cuts
every level with a tile per worker in one balanced tiles dispatch. Both are bitwise the
serial plan (src/tools/gates/zrf_mt_gate.c). Above ~390625 the odd routes build no c2r plan at
all, so those cells are the flat DIT's alone, gated by the roundtrip through the r2c routes.

### K=1 INTERLEAVED r2c and c2r — odd N without a chain on the real Bluestein, the 682 cells 65..2047 and 12 large cells vs MKL (2026-10-01)

Out of place, natural order, one thread, MKL DFTI in its CCE home layout; the ratio is
MKL / ours, the worse of the two order flips. The cells: every odd N in 65..2047 with a
prime factor of 53 or more (291 primes, 391 composites) -- the odd cells the real flat DIT
has no chain for, served until now by the odd routes (the c2c prime route on the widened
input). Runs `zrb_odd_{r2c,c2r}_2026-10-01` (the stripped-store protocol: the cells raced
at create, the Bluestein's length and inner swept against the routes, the verdict banked
and replayed); `before` = the same cell in `real_2_2048_*_2026-09-30`.

```
 r2c engine      cells   <0.8   <1.0    p10    med    p90   gmean   before med
 Bluestein         657      0      1   1.59   2.14   3.47    2.22        1.13
 odd route          25      0      0   1.44   2.23   4.27    2.20        2.31
 ALL               682      0      1   1.59   2.15   3.47    2.22        1.14
```

```
 c2r engine      cells   <0.8   <1.0    p10    med    p90   gmean   before med
 Bluestein         658      0      0   1.60   2.15   3.46    2.21        1.16
 odd route          24      0      0   1.46   2.28   4.30    2.26        2.34
 ALL               682      0      0   1.58   2.15   3.46    2.21        1.17
```

```
 class / band       r2c cells  median  before   <1.0  |  c2r cells  median  before   <1.0
 prime                    291    2.11    1.16      1  |        291    2.07    1.17      0
 composite                391    2.29    1.12      0  |        391    2.25    1.16      0
 65..256                   44    2.34    1.98      0  |         44    2.33    1.99      0
 257..512                  77    2.27    1.28      0  |         77    2.26    1.25      0
 513..1024                173    1.95    1.13      1  |        173    1.95    1.14      0
 1025..2048               388    2.18    1.11      0  |        388    2.15    1.15      0
```

r2c: the Bluestein's length is 1.49-2.39x N (median 1.63; the complex route's is 2-4x); inners ztt 459, 2p 137, 3p 61.
c2r: the Bluestein's length is 1.49-2.39x N (median 1.63; the complex route's is 2-4x); inners ztt 457, 2p 137, 3p 64.
The weakest cells: r2c 971 (0.97), 1013 (1.06), 967 (1.09), 863 (1.15), 929 (1.16), 883 (1.16), 907 (1.24), 879 (1.25); c2r 929 (1.15), 985 (1.21), 983 (1.22), 865 (1.26), 921 (1.26), 879 (1.26), 947 (1.26), 863 (1.27).
The strongest: r2c 83 (6.23), 89 (6.18), 249 (5.87), 415 (5.36), 79 (5.34); c2r 89 (6.12), 83 (6.06), 249 (5.74), 415 (5.33), 79 (5.18).
r2c: control cell 16 readings, 0.860..1.197.
c2r: control cell 16 readings, 1.073..1.282.

The large cells, one thread (runs `zrb_big_{r2c,c2r}_2026-10-01`):

```
          N   r2c engine            ours us   MKL us  vs MKL  |  c2r engine            ours us   MKL us  vs MKL
       4099   zrb 7168/4.7.8.8.4       24.1     54.5    2.26  |    zrb 7168/4.7.8.4.8       23.6     55.5    2.35
       6563   zrb 10240/4.5.8.8.8      28.1     57.3    2.04  |    zrb 10240/4.5.8.8.8      28.2     58.5    2.08
      10007   zrb 16384/8.8.8.8.4      48.3    111.3    2.30  |    zrb 16384/8.8.4.4.4.     47.8    113.5    2.37
      16411   zrb 28672/8.7.8.4.4.     96.6    302.3    3.13  |    zrb 28672/4.7.4.4.8.    101.7    310.9    3.06
      30011   zrb 49152/8.8.8.4.3.    176.0    313.7    1.78  |    zrb 49152/4.3.8.8.8.    211.1    326.9    1.55
      50021   zrb 81920/8.8.5.8.4.    356.5    736.2    2.06  |    zrb 81920/8.8.5.8.8.    334.5    752.2    2.25
      65537   oddr                    392.0   1737.1    4.43  |    oddr                    413.5   1767.0    4.27
     100003   zrb 163840/8.8.5.8.8    782.2   1777.9    2.27  |    zrb 163840/8.5.8.8.8    823.8   1811.8    2.20
     131071   zrb 196608/8.8.8.3.4    968.4   1820.3    1.88  |    zrb 196608/8.8.8.4.3    984.5   1836.9    1.87
```
r2c: median 2.26x over 9 cells (min 1.78, max 4.43); control cell 4 readings, 1.178..1.194.
c2r: median 2.25x over 9 cells (min 1.55, max 4.27); control cell 4 readings, 1.261..1.277.
65537 stays with the odd routes (a Fermat prime: Rader at 65536). 262147, 524287 and 1000003 are
REFUSED in both directions: the Bluestein needs an inner at M >= (3N-1)/2 and the inner pool ends
at 262144 (the ZTT band), and the routes' complex child at those N has none either.

AGAINST FFTW (3.3.10, FFTW_MEASURE; the same banked plans replayed, runs `zrb_odd_{r2c,c2r}_fftw_2026-10-01`,
`zrb_big_{r2c,c2r}_fftw_2026-10-01`; the ratio is FFTW / ours, the worse flip):

```
 vs FFTW            r2c cells  median  gmean   <1.0  |  c2r cells  median  gmean   <1.0
 ALL                      682    3.38   3.20      0  |        682    3.32   3.17      0
 prime                    291    3.83   3.75      0  |        291    3.80   3.70      0
 composite                391    2.96   2.85      0  |        391    2.96   2.82      0
 65..256                   44    4.22   3.94      0  |         44    4.06   3.84      0
 257..512                  77    3.86   3.54      0  |         77    3.86   3.49      0
 513..1024                173    2.94   2.81      0  |        173    2.96   2.80      0
 1025..2048               388    3.45   3.25      0  |        388    3.44   3.21      0
```
The weakest vs FFTW: r2c 885 (1.23), 915 (1.30), 795 (1.31), 689 (1.33), 1431 (1.38), 871 (1.44); c2r 885 (1.25), 795 (1.28), 871 (1.33), 915 (1.33), 689 (1.39), 869 (1.40).
r2c: control cell 16 readings, 1.147..1.203.
c2r: control cell 16 readings, 1.085..1.106.
The large cells vs FFTW: 4099 r2c 3.53 / c2r 3.51; 6563 r2c 4.13 / c2r 3.58; 10007 r2c 3.91 / c2r 3.97; 16411 r2c 3.40 / c2r 3.43; 30011 r2c 3.43 / c2r 3.41; 50021 r2c 3.22 / c2r 3.11; 65537 r2c 2.30 / c2r 2.21; 100003 r2c 4.57 / c2r 4.51; 131071 r2c 5.18 / c2r 5.02.

### K=1 INTERLEAVED r2c and c2r — odd N on the real flat DIT vs FFTW, the 324 smooth odd cells and the 19 large cells (2026-10-01)

Out of place, natural order, one thread; FFTW 3.3.10 (vcpkg's fftw3.dll bound at run time,
FFTW_MEASURE); the ratio is FFTW / ours, the worse of the two order flips. The same cells and
the same banked plans as the MKL entries above, replayed from the calibrated store (runs
`zrf2_odd_{r2c,c2r}_fftw_2026-10-01`, `zrf2_big_{r2c,c2r}_fftw_2026-10-01`). `vs MKL` is the same
cell from the MKL run of the same day.

```
 r2c engine      cells   <0.8   <1.0    p10    med    p90   gmean   vs MKL med
 flat DIT          312      0      0   2.23   3.62   4.57    3.38        3.89
 mono                2      1      1   0.70   0.90   1.09    0.88        1.40
 odd route          10      0      0   2.39   2.56   2.87    2.53        3.67
 ALL               324      1      1   2.21   3.58   4.55    3.32        3.85
```

```
 c2r engine      cells   <0.8   <1.0    p10    med    p90   gmean   vs MKL med
 flat DIT          317      1      1   2.60   4.13   5.04    3.80        4.43
 mono                2      1      2   0.69   0.78   0.87    0.78        1.51
 odd route           5      0      0   2.36   2.55   2.80    2.53        3.63
 ALL               324      2      3   2.50   4.10   5.00    3.73        4.39
```

```
 size band        r2c cells  vs FFTW   <1.0  vs MKL  |  c2r cells  vs FFTW   <1.0  vs MKL
 9..64                   14     2.07      1    1.34  |         14     2.20      3    1.48
 65..256                 52     2.58      0    2.60  |         52     2.85      0    3.28
 257..512                51     3.28      0    3.76  |         51     3.91      0    4.43
 513..1024               83     3.88      0    4.23  |         83     4.36      0    4.83
 1025..2048             124     3.87      0    4.22  |        124     4.33      0    4.70
```

The weakest cells vs FFTW: r2c 15 (0.70), 9 (1.09), 25 (1.14), 135 (1.48), 567 (1.71), 49 (1.77), 125 (1.81), 75 (1.82); c2r 15 (0.69), 25 (0.80), 9 (0.87), 135 (1.46), 65 (1.77), 165 (1.77), 45 (1.79), 125 (1.81).
The strongest: r2c 969 (5.74), 1083 (5.58), 1173 (5.47), 1311 (5.46), 1615 (5.44); c2r 1173 (6.03), 1445 (6.03), 1615 (5.94), 629 (5.89), 527 (5.85).
r2c: control cell 10 readings, 1.137..1.152.
c2r: control cell 10 readings, 1.110..1.142.

The large cells, one thread:

```
          N   r2c ours us  FFTW us  vs FFTW  vs MKL  |  c2r ours us  FFTW us  vs FFTW  vs MKL
       3375          3.1      6.7     2.18    1.99  |           3.0      7.5     2.49    2.29
       6561          7.1     17.4     2.44    2.08  |           7.3     18.9     2.59    2.23
      10125         11.2     23.4     2.09    2.01  |           9.9     28.0     2.83    2.51
      16875         18.4     41.8     2.27    2.17  |          17.1     49.9     2.92    2.60
      30375         34.3     80.9     2.36    2.17  |          32.4     96.9     2.99    2.63
      50625         80.4    139.5     1.74    2.20  |          57.0    165.5     2.90    2.52
      59049         76.2    197.6     2.59    2.23  |          73.8    212.4     2.88    2.43
      78125        111.2    259.7     2.33    1.89  |          97.8    273.9     2.80    2.16
     117649        193.3    482.4     2.50    1.70  |         172.7    513.2     2.97    2.08
     151875        225.0    673.6     2.99    2.08  |         200.5    763.4     3.81    2.72
     177147        290.2    882.8     3.04    2.07  |         264.0    964.5     3.65    2.75
     253125        462.1   1106.8     2.40    2.26  |         367.3   1339.1     3.65    3.21
     390625        697.0   1919.0     2.75    2.01  |         625.5   2152.6     3.44    2.62
     531441       1007.6   3179.3     3.15    2.11  |         854.7   3383.6     3.96    3.12
     759375       1467.6   3899.5     2.66    1.96  |        1364.9   4711.7     3.45    2.92
    1265625       2823.8   7641.3     2.71    2.67  |        3111.6   8953.3     2.88    2.61
    1594323       3955.0  13015.0     3.29    2.79  |        4486.9  13372.6     2.98    1.72
    1953125       5861.4  14576.0     2.49    2.30  |        6877.5  14813.2     2.15    1.89
    4782969      16330.1  60796.3     3.72    3.28  |       18818.1  48451.1     2.58    2.73
```
r2c: vs FFTW median 2.50x over 19 cells (min 1.74, max 3.72); control cell 4 readings, 1.121..1.144.
c2r: vs FFTW median 2.92x over 19 cells (min 2.15, max 3.96); control cell 4 readings, 1.092..1.109.
The weakest large cell, 50625 r2c (1.74), is ours: its own time (80 us) sits above 59049's (76 us),
the 5^6 verdict's cost, the same in the MKL run of the day.

### K=1 INTERLEAVED r2c and c2r — every power of two 2..2^23 vs MKL and FFTW (2026-09-30)

Out of place, natural order, one thread; the ratio is comparator / ours, the worse of the
two order flips. Four runs on one store, so both comparators face the same banked plan:
`real_pow2_{r2c,c2r}_{mkl,fftw}_2026-09-30` (controls 1.11..1.27, tight within each run).
The rows from 2^20 up are the real four-step's, re-run the same day with the engine in the
door (`zfsr_top_{r2c,c2r}_{mkl,fftw}_2026-09-30`, controls 1.08..1.27); they supersede the
zr2c readings of the first runs (r2c 1.02 / 1.20 / 1.20 / 1.16 and c2r 0.77 / 0.84 / 0.89 /
0.89 vs MKL at 2^20..2^23).

```
                 ------------- r2c -------------   ------------- c2r -------------
      N          engine    ours ns    MKL   FFTW   engine    ours ns    MKL   FFTW
 2^1          2  zr2c            9   1.29   0.43   -               -      -      -
 2^2          4  mono            4   3.02   1.12   mono            4   3.08   0.98
 2^3          8  mono            6   2.24   1.12   mono            6   2.27   0.96
 2^4         16  mono           10   1.32   0.95   pair           12   1.35   0.83
 2^5         32  pair           18   1.12   1.02   pair           16   1.35   1.22
 2^6         64  pair           26   1.15   1.31   pair           25   1.35   1.33
 2^7        128  zr2c           51   1.11   1.01   zr2c           54   1.15   1.02
 2^8        256  zr2c          101   1.26   1.01   zr2c          110   1.16   0.94
 2^9        512  zr2c          200   1.30   1.04   ZTT-r         235   1.11   0.86
 2^10      1024  zr2c          422   1.26   1.00   ZTT-r         482   1.11   0.90
 2^11      2048  zr2c          967   1.24   1.04   ZTT-r        1026   1.22   1.02
 2^12      4096  zr2c         2093   1.19   1.15   ZTT-r        2168   1.25   1.11
 2^13      8192  zr2c         4573   1.31   1.23   ZTT-r        4624   1.35   0.95
 2^14     16384  ZTT-r        9857   1.30   1.31   ZTT-r        9744   1.35   1.32
 2^15     32768  zr2c        21464   1.27   1.25   ZTT-r       20277   1.38   1.34
 2^16     65536  ZTT-r       45856   1.20   1.28   ZTT-r       47510   1.24   1.27
 2^17    131072  zr2c       103370   1.41   1.44   ZTT-r      107167   1.44   1.24
 2^18    262144  ZTT-r      274013   1.23   1.41   ZTT-r      256253   1.41   1.61
 2^19    524288  ZTT-r      654800   1.32   1.42   ZTT-r      693663   1.14   1.40
 2^20   1048576  4-step    1451825   1.28   1.39   4-step    1970763   0.93   1.12
 2^21   2097152  4-step    3432225   1.51   1.74   4-step    4889475   0.96   1.18
 2^22   4194304  4-step    8807675   1.46   1.68   4-step   12151400   0.99   1.22
 2^23   8388608  4-step   21884950   1.35   1.47   4-step   26218537   1.05   1.21
```

```
 contract        cells   median   gmean   <1.0
 r2c vs MKL         23     1.29    1.36      0
 r2c vs FFTW        23     1.23    1.17      2
 c2r vs MKL         22     1.25    1.29      3
 c2r vs FFTW        22     1.15    1.12      7
```

r2c is ahead of MKL at every power of two and behind FFTW only at 2 (no mono kernel) and 16.
From 2^20 up the serving is the real four-step (il/real/zfsr.h): the 1D c2c four-step at N/2
with the Hermitian fold fused into its order sweep, so the fold pass, the natural transpose and
the copy back that zr2c paid around the same child are gone. c2r there sits just under MKL
(0.93 to 0.99 at 2^20..2^22): the four-step's backward is slower than its forward and the
out-of-place destination is written cold. c2r is also soft against FFTW at 16, 256..1024 and
8192 (0.83 to 0.95). N = 2 c2r is refused.

### K=1 INTERLEAVED r2c and c2r — every power of two at T=8 vs MKL at T=8 (2026-09-30)

One transform across eight threads, out of place, natural order; MKL DFTI at eight threads;
the ratio is MKL / ours, the worse of the two order flips. Runs `real_pow2_{r2c,c2r}_mt8_2026-09-30`
(controls 1.20..1.25 and 1.26..1.33). A threaded plan's verdict is its own row (`nthreads=8`):
the door raced the engines at eight threads. `engaged` = threaded executes counted in the timed
arm (0 = a serial verdict). `scale` = the same library's one-thread time of the same day over its
eight-thread time. Cells below 2^12 are serial verdicts on both sides and are left out.

```
 r2c     N  engine at T=8                         engaged    ours ns  MKL@8 ns      x  scale  MKL scale
      4096  zr2c                                      0       2093      2525   1.21  1.00x      0.99x
      8192  zr2c                                      0       4732      6061   1.28  0.97x      0.99x
     16384  ZTT-r 8.4.8.8.4 tile 2048, tiles       2476       7808     10443   1.34  1.26x      1.23x
     32768  ZTT-r 8.4.8.8.8 tile 2048, tiles       1301      14182     17231   1.22  1.51x      1.59x
     65536  ZTT-r 4.4.8.4.8.8 tile 512, tiles       621      18169     24869   1.37  2.52x      2.21x
    131072  ZTT-r 4.4.8.8.8.8 tile 1024, tiles      311      28923     51227   1.77  3.57x      2.85x
    262144  ZTT-r 4.4.8.4.4.8.8 tile 2048, tiles    161      56533    105120   1.86  4.85x      3.20x
    524288  ZTT-r 8.4.4.4.8.8.8 tile 2048, tiles     92     110975    193388   1.74  5.90x      4.46x
   1048576  four-step 512x1024                      218     282537    374800   1.33  5.14x      4.96x
   2097152  four-step 512x2048                      182     622600   1306988   2.10  5.51x      3.96x
   4194304  four-step 512x4096                      186    1718088   3738063   2.18  5.13x      3.45x
   8388608  four-step 2048x2048                     182    6943387   9644238   1.39  3.15x      3.06x
```

```
 c2r     N  engine at T=8                         engaged    ours ns  MKL@8 ns      x  scale  MKL scale
      4096  ZTT-r 4.8.4.4.4 tile 0, serial            0       2137      2702   1.26  1.01x      1.00x
      8192  ZTT-r 8.4.4.4.8 tile 512, tiles        4891       4114      6251   1.52  1.12x      1.00x
     16384  ZTT-r 4.4.4.4.4.8 tile 1024, tiles     3341       5223     10309   1.97  1.87x      1.28x
     32768  ZTT-r 4.4.4.8.4.8 tile 2048, tiles     1231      10999     16601   1.51  1.84x      1.69x
     65536  ZTT-r 4.8.8.4.4.8 tile 1024, tiles      621      17526     29639   1.69  2.71x      1.99x
    131072  ZTT-r 4.4.4.8.4.4.8 tile 512, tiles     574      27523     49377   1.79  3.89x      3.12x
    262144  ZTT-r 4.4.4.8.4.8.8 tile 2048, tiles    305      57287    100473   1.75  4.47x      3.59x
    524288  ZTT-r 4.8.4.4.8.8.8 tile 512, tiles      91     116750    185912   1.59  5.94x      4.26x
   1048576  four-step 512x1024                      184     378150    364500   0.96  5.21x      5.04x
   2097152  four-step 1024x1024                     182    1020000   1155963   1.13  4.79x      4.06x
   4194304  four-step 512x4096                      182    2713675   3650100   1.34  4.48x      3.29x
   8388608  four-step 2048x2048                     182    7720925   9699225   1.26  3.40x      2.85x
```

```
 contract                      cells   median   <1.0
 r2c, 2^14..2^23                  10     1.57      0
 c2r, 2^14..2^23                  10     1.55      1
```

From 2^13 or 2^14 to 2^19 the serving is ZTT-r THREADED (il/real/zttr_mt.h): the ZTT's threaded
walk with the Hermitian fold staying fused in the last forward stage and the first backward one,
each taking a range of columns; the TILES arm (a tile's whole prefix on one thread) wins every
threaded cell, and the threaded output is bitwise the serial run (src/tools/gates/zttr_mt_gate.c).
From 2^20 the real four-step serves with its order sweeps cut over the threads. The one cell
below parity is c2r at 2^20 (0.96). Scaling is 1.3x at 2^14, 2.5x at 2^16 and 5.9x at 2^19:
below 2^16 a transform of 10 to 25 us cannot pay for a fork-join per stage, and at 2^23 every
pass is bound by memory (3.2x, as MKL's 3.1x). Odd N has no threaded real form yet.

### K=1 INTERLEAVED DST-II and DST-III — 26 lengths vs MKL and FFTW, the gauntlet (2026-11-14)

`VFFT_DST2` and `VFFT_DST3`: N reals in, N reals out, one transform, natural order, out of
place, one thread; the ratio is comparator / ours, the worse of the two order flips. Four runs
under one name on the shipped store, so both comparators face the same banked plan:
`dst_1d_2026-11-14` (files `_dst2`, `_dst3`, `_dst2_fftw`, `_dst3_fftw`; controls at 4096:
1.59..1.60 and 2.04..2.07 vs MKL, 2.12..2.14 and 2.31..2.35 vs FFTW). FFTW is `RODFT10` /
`RODFT01` under FFTW_MEASURE, out of place: the same definition and scale as ours. MKL is the
staggered sine transform of its Trigonometric Transform interface, which exists in place only
(N + 1 doubles); its timed arm is in place. `ours ns` is the MKL run's reading. `engine` is the
real FFT inside the DST as the store names it: zrp the real pair, zr2c the complex transform at
N/2 with the fold around it, zttr ZTT-r, zfsr the real four-step, zrf the real flat DIT (odd N),
zrb the real Bluestein (odd N without a chain).

```
                -------- DST-II ---------------   -------- DST-III --------------
         N      engine    ours ns    MKL   FFTW   engine    ours ns    MKL   FFTW
        64      zrp            44   2.05   1.79   zrp            42   2.50   1.89
       100      zr2c           69   2.19   2.42   zrp            70   2.38   2.21
       125      zrf           142   1.54   1.90   zrf           135   1.88   1.95
       128      zr2c           75   2.07   2.13   zrp            78   2.37   1.98
       256      zr2c          145   2.08   2.53   zrp           163   2.16   2.25
       512      zr2c          300   2.01   2.63   zr2c          338   2.03   2.24
      1000      zr2c          808   1.86   2.28   zr2c         1013   1.62   1.81
      1001      zrf           976   2.21   2.72   zrf          1074   2.41   2.44
      1024      zttr          700   1.73   2.62   zttr          778   1.76   2.25
      1536      zttr         1284   1.74   2.07   zttr         1226   2.00   2.03
      2048      zr2c         1767   1.46   2.09   zttr         1679   1.77   2.09
      3125      zrf          4432   1.67   1.80   zrf          4464   2.14   1.96
      3840      zttr         3726   1.71   2.22   zttr         3269   2.14   2.43
      4096      zr2c         3832   1.58   2.08   zttr         3329   2.04   2.33
      8192      zr2c         8047   1.60   2.25   zttr         6776   2.08   2.50
     10000      zr2c        12408   1.50   1.91   zr2c        13064   1.55   1.82
     10007      zrb         53554   2.19   3.34   zrb         52555   2.31   3.31
     16384      zttr        16987   1.57   2.34   zttr        13943   2.10   2.72
     32768      zr2c        36116   1.52   2.37   zttr        46225   1.48   2.71
     65536      zttr        86554   1.35   2.32   zttr        83697   1.48   2.12
     65537      zrb        603726   3.00   1.49   zrb        592049   3.02   1.44
    100000      zr2c       156100   1.35   2.26   zr2c       171974   1.32   1.96
    131072      zr2c       194507   1.29   2.91   zttr       202537   1.34   2.83
    262144      zttr       471873   1.24   2.53   zr2c       537773   1.15   2.40
    524288      zr2c      1147713   1.25   2.52   zr2c      1277313   1.19   2.25
   1048576      zfsr      2808737   1.10   2.53   zfsr      3382738   0.98   2.11
```

```
 contract           cells   median   gmean    min    max   <1.0
 DST-II  vs MKL        26     1.63    1.68   1.10   3.00      0
 DST-II  vs FFTW       26     2.30    2.28   1.49   3.34      0
 DST-III vs MKL        26     2.02    1.83   0.98   3.02      1
 DST-III vs FFTW       26     2.23    2.20   1.44   3.31      0
```

Both transforms are ahead of FFTW at every length and ahead of MKL at every length but one:
DST-III at 2^20 reads 0.98 in one order and 1.03 in the other. The margin over MKL narrows
with size, from 2.05..2.50 at 64..256 to 0.98..1.48 from 65536 up (the prime 65537 apart, 3.0);
the margin over FFTW holds (lowest at 65537, 1.49 and 1.44). DST-III at 32768 read 46.2 and
35.5 us in the MKL run and 29.0 and 29.3 us in the FFTW run that followed: the MKL run's cell
was disturbed, and its 1.48 is the lower of 1.48 and 1.72.

A DST is one reorder pass, one real FFT of length N and one rotation pass (il/real/dst.h),
with the DST's sign flip and reversal folded into the two passes. The planner times every
candidate real FFT as the whole DST and banks the winner on the DST's own row (`t=dst2` /
`t=dst3` in wisdom2_real.txt), so the engine is the DST's own choice: it differs between the
two transforms at 9 of the 26 lengths.

Ours agrees with FFTW's transform of the same input to 8.4e-16 or better at every cell (the
largest elementwise difference over the largest output). Against MKL's output, scaled to ours,
the difference grows with N: 2e-15 at 64, 2.0e-13 (DST-II) and 1.3e-12 (DST-III) at 4096,
8.9e-10 and 1.6e-8 at 2^20.

### K=1 INTERLEAVED DCT-II, DCT-III, DCT-IV and DST-IV — against MKL, estimate plans, the gauntlet (2026-11-23)

`VFFT_DCT2`, `VFFT_DCT3`, `VFFT_DCT4` and `VFFT_DST4`: N reals in, N reals out, one transform, out of
place, planned by `VFFT_FLAG_ESTIMATE` (formulas, nothing measured). The ratio is MKL's time over
VectorFFT's, so above 1.00 VectorFFT is the faster one; it is the worse of the two order flips. MKL is
its Trigonometric Transform interface, which exists in place only: the staggered cosine transform for
DCT-II (its backward) and DCT-III (its forward), the staggered2 cosine and sine transforms for DCT-IV
and DST-IV; its timed arm is in place. One run of each cell on the i9-14900KF, AVX2: a first reading,
not the 26-length run of the section above.

The files, under `gauntlet/results/`:

- `dct_first_look_avx2_2026-11-23`: `gauntlet_dct2_est.csv` and `gauntlet_dct3_est.csv`, one thread, 8 lengths (controls at
  4096: 1.47..1.48 and 1.72..1.73). Its `gauntlet_dct4_est.csv` and `gauntlet_dst4_est.csv` hold DCT-IV and
  DST-IV with an even length on a real FFT of N, the form before commit a5fb3f60.
- `dct4_direct_avx2_2026-11-23`: DCT-IV and DST-IV with an even length on a complex FFT of N/2, the form the
  library has. `gauntlet_dct4_est.csv` and `gauntlet_dst4_est.csv`: one thread, 10 lengths (controls
  2.21..2.24 and 2.32..2.36). `gauntlet_dct4_mt8_est.csv` and `gauntlet_dst4_mt8_est.csv`: 8 threads, 5 lengths
  (controls 2.18..2.24 and 2.29..2.36).

One thread:

```
             ----- DCT-II ----  ---- DCT-III ----  ----- DCT-IV ----  ----- DST-IV ----
         N     ours ns    MKL     ours ns    MKL     ours ns    MKL     ours ns    MKL
        64          44   2.10          43   2.25          40   2.96          40   3.06
      1000         793   1.96        1009   1.55         850   2.25         845   2.36
      1024         704   1.82         755   1.70         690   2.35         689   2.48
      4096        3832   1.46        3289   1.72        3157   2.24        3176   2.34
     10000           -      -           -      -       10859   2.09       10831   2.14
     10007       60587   2.03       54910   2.21       62564   1.95       64740   1.90
     65536       78639   1.28       81805   1.26       74669   1.74       74934   1.81
    100000           -      -           -      -      135297   1.83      135338   1.91
    100003     1054223   1.74     1089995   1.66     1042462   1.79     1058305   1.78
   1048576     2767825   1.04     3321612   0.86     3206125   1.04     3218575   1.08
```

Eight threads:

```
             ----- DCT-IV ----  ----- DST-IV ----
         N     ours ns    MKL     ours ns    MKL
     65536       69085   1.95       68525   2.02
    100000      110269   2.20      110359   2.36
    262144      280927   2.51      280227   2.60
   1048576     1663950   2.04     1679113   2.13
   4194304     9048463   1.99     8580950   2.40
```

```
 transform threads   cells   median   gmean    min    max   <1.0
 DCT-II          1       8     1.78    1.64   1.04   2.10      0
 DCT-III         1       8     1.68    1.59   0.86   2.25      1
 DCT-IV          1      10     2.02    1.96   1.04   2.96      0
 DST-IV          1      10     2.03    2.02   1.08   3.06      0
 DCT-IV          8       5     2.04    2.13   1.95   2.51      0
 DST-IV          8       5     2.36    2.29   2.02   2.60      0
```

DCT-II, DCT-IV and DST-IV are ahead of MKL at every length, on one thread and on eight. DCT-III is
ahead at seven of its eight lengths and behind at 2^20, where both orders read 0.86.
On one thread the margin narrows with size, to 1.04..1.08 at 2^20; on eight threads DCT-IV and DST-IV
hold 1.95..2.60 from 65536 to 4194304. With the earlier form of an even length, DCT-IV and DST-IV read
0.73 and 0.74 at 2^20 and 1.23..2.01 at the even lengths below it (the first folder's `_dct4` and
`_dst4` files).

The `rt_err` column of these files is the largest difference from MKL's output of the same input, over
the largest output. It is 5e-16 to 4e-14 at 64 and grows with N: at 2^20 on one thread 1.6e-09 (DCT-II),
9.1e-08 (DCT-III), 5.6e-05 (DCT-IV) and 1.3e-03 (DST-IV), and 1.1e-02 for DST-IV at 4194304 on eight threads.
That difference is not VectorFFT's: `dct_gate` holds the four transforms to 2.05e-15 against their
definitions summed in long double, at every N to 300 and at 25 larger lengths to 2^20.

A DCT-II or DCT-III is one reorder pass, one real FFT of length N and one rotation pass
(il/real/dct.h): the DST's steps without its sign flip and reversal. A DCT-IV or DST-IV is one FFT
between two passes (il/real/dct4_dst4.h): at an even N a complex FFT of N/2 between two rotations, at
an odd N a real FFT of N on the input permuted with signs. Each FFT is the cell's own child, on the
cell's own row (`t=dct2`, `t=dct3`, `t=dct4`, `t=dst4` in wisdom2_real.txt).

### 1D ODD c2c — the K=1 IL tier for odd N (2026-09-06)

```
 N        route (banked)                          vfft (µs)   MKL (µs)   vs MKL
───────────────────────────────────────────────────────────────────────────────
 405      chain3 9·9·5                               0.39       0.55      1.42×
 1215     chain3 15·9·9                              2.00       2.11      1.06×
 3125     flat 5·5·5·5·5 t.t.t.o                     5.92       6.13      1.04×
 4095     chain3 21·13·15                            6.77       8.40      1.24×
 6561     flat 9·9·9·9 t.t.o tw729                  13.82      15.73      1.14×
 15625    flat 5·5·5·5·5·5 t.t.t.t.o tw625          32.40      35.72      1.10×
 16807    flat 7·7·7·7·7 t.t.t.o                    35.70      38.53      1.08×
 19683    flat 9·3·9·9·9 t.t.t.o tw729              43.94      52.69      1.20×
 59049    flat 9·9·3·9·3·9 t.t.t.t.n               183.5      185.7       1.01×
 78125    flat 5·5·5·5·5·5·5 t.t.t.t.t.o tw625     215.4      277.3       1.29×
 98415    flat 9·9·5·9·9·3 t.m.t.n.o               295.7      353.9       1.20×
 117649   flat 6 stages m.t.t.t.o                  326.3      370.5       1.14×
 137781   flat 6 stages t.t.m.t.o                  447.6      537.5       1.20×
 177147   flat 9·9·9·3·9·9 t.t.t.t.o tw19683       540.1      699.7       1.30×
 194481   flat 6 stages t.t.t.t.o                  623.4      802.2       1.29×
```

```
 N        natural (µs)   scrambled (µs)   natural/scrambled
 1215         2.4             2.3            1.04×
 4095         9.6             8.6            1.12×
 6561        14.0            13.0            1.08×
 19683       53.7            50.3            1.07×
 59049      154.8           137.9            1.12×
 78125      244.6           214.7            1.14×
 98415      346.3           309.0            1.12×
```

```
 N        plane    widest span   natural   scrambled
 98415    1.5 MB   10935          0.98      0.99   (fits L2: the race banks 0)
 177147   2.7 MB   19683          0.86      0.91
 194481   3.0 MB   21609          0.85      0.83
 245025   3.7 MB   27225          0.95      0.93
```

### 1D ODD c2c — the K=1 IL tier MULTITHREADED (2026-09-07)

```
 N         serial (ns)   MT (ns)   speedup   verdict
──────────────────────────────────────────────────────
 6561          14,759     8,890     1.7×    tiles/tw729
 15625         38,053    17,167     2.2×    tiles/tw625
 16807         38,134    16,461     2.3×    tiles/tw2401
 19683         46,438    16,786     2.8×    tiles/tw729
 59049        160,497    39,382     4.1×    tiles/tw729
 78125        280,064    89,413     3.1×    tiles/tw125
 98415        287,983    54,429     5.3×    tiles/tw1215
 117649       353,283    59,150     6.0×    tiles/tw16807
 137781       389,016    83,332     4.7×    tiles/tw1701
 177147       593,023   100,606     5.9×    tiles/tw2187
 194481       594,571   118,306     5.0×    tiles/tw3087
```

```
 N          O-NATIVE T=8 (ns)   MKL T=8 (ns)   vs MKL   elementwise
──────────────────────────────────────────────────────────────────────
 6561                 8,125          11,908    1.47×    1.1e-15
 15625               16,247          19,790    1.22×    6.9e-16
 16807               13,997          25,336    1.81×    1.3e-15
 19683               16,982          24,141    1.42×    1.5e-15
 59049               40,424          55,958    1.38×    1.5e-15
 78125               77,712          62,168    0.80×    1.1e-15
 98415               51,840         104,995    2.03×    1.6e-15
 117649              59,569         118,100    1.98×    1.1e-15
 137781              70,507         121,657    1.73×    1.5e-15
 177147              90,027         159,173    1.77×    1.4e-15
 194481              97,440         195,170    2.00×    1.3e-15
──────────────────────────────────────────────────────────────────────
                                              10/11 win, median ~1.73×
```

### 2D NATURAL order — native tier, both transforms, multithreaded (2026-09-04)

```
 cell            transform   ST (µs)   MT (µs)   speedup   verdict
──────────────────────────────────────────────────────────────────────
 1024x256        r2c          381.6      62.5      6.11×    threaded
 512x128         r2c           81.7      19.6      4.17×    threaded
 256x64          r2c           21.9      14.3      1.53×    threaded
 63x64 (odd)     r2c            4.2        —         —      serial (race)
 1024x128        c2c          302.7     135.3      2.24×    threaded (strips)
 256x64          c2c           37.8      15.2      2.49×    threaded (blocks)
 63x64 (odd)     c2c            7.8       4.3      1.81×    threaded (strips)
 512x64          c2c           61.1      55.0      1.11×    threaded (blocks)
```

## 4. vs MKL — 2D R2C

### Single-thread

```
 N1×N2      dag/MKL    order
──────────────────────────────────
 64×64       0.86×     scrambled
 128×128     0.85×     scrambled
 256×256     0.80×     scrambled
 512×512     0.89×     scrambled
──────────────────────────────────
 median     ~0.85×     (best-of-3)
```

### Multi-threaded (T=8)

```
 N1×N2     dag-T8 (ns)   dag self-scale ST→T8
──────────────────────────────────────────────
 64×64          6,734    0.78×  (overhead)
 128×128       23,271    0.96×
 256×256       70,010    1.71×
 512×512      415,188    1.38×
```

### 2D C2R (backward)

```
 N1×N2     dag/MKL   order
──────────────────────────────────
 64×64      0.84×    scrambled
 128×128    0.95×    scrambled
 256×256    0.75×    scrambled
 512×512    0.95×    scrambled
──────────────────────────────────
 median    ~0.89×    (single-thread)
```

#### 2D C2R — multi-threaded (T=8)

```
 N1×N2     dag-T8 (ns)   dag self-scale ST→T8
──────────────────────────────────────────────
 64×64          6,007    0.78×  (overhead)
 128×128       22,144    0.91×  (overhead)
 256×256       66,169    1.59×
 512×512      328,031    1.53×
```

### 2D R2C/C2R — the NATIVE INTERLEAVED tier vs MKL CCE (2026-08-26)

```
 N1×N2        r2c nat/MKL   c2r nat/MKL
────────────────────────────────────────
 64×64           1.46×         1.09×
 256×256         1.37×         1.50×
 512×512         2.22×         2.18×
 1024×1024       1.66×         2.25×
 16×4096         1.29×         1.13×
 4096×16         1.03×         1.02×
 32×1024         1.49×         1.07×
 64×256          1.68×         1.33×
 4096×64         1.83×         1.66×
 8192×64         2.20×         1.90×
────────────────────────────────────────
 20/20 rows ≥ parity vs MKL.
 Median r2c ~1.5×, c2r ~1.4×.
```

### 2D R2C/C2R — the native tier MULTITHREADED (2026-08-27)

```
 N1×N2       r2c      c2r      raced column verdict
────────────────────────────────────────────────────
 128×64     1.45×    1.64×    threaded (marginal cell)
 512×32     1.54×    1.31×    serial — banked "no"
 256×256    1.55×    1.19×    marginal, run-dependent
 512×512    4.19×    6.34×    threaded
 1024×1024  7.69×    7.70×    threaded
```

### 1D C2C — full sweep

```
Category       Cells    Min   Median    Max    Mean
─────────────────────────────────────────────────────
Small (N≤128)    15   1.86×   4.10×   8.70×   4.60×
Power-of-2       30   1.34×   3.08×  15.89×   4.28×
Composite        33   1.82×   3.45×  15.07×   4.93×
Odd composite    18   1.38×   3.67×   6.29×   3.72×
Mixed deep       18   1.50×   5.28×  11.38×   5.11×
Prime powers     30   1.37×   5.09×  17.79×   6.85×
Genfft (R=11/13) 15   1.85×   3.25×  10.94×   4.52×
Rader primes     24   1.07×   2.23×   4.05×   2.38×
Bluestein primes 24   0.92×   1.15×   1.74×   1.22×
─────────────────────────────────────────────────────
OVERALL         207   0.92×   3.21×  17.79×   4.25×

Wins vs FFTW3: 202/207 (97.6%)
```

| Cell | Factors | Ratio |
|------|---------|------:|
| N=390625 (5^8) K=256 | 5×5×5×5×5×5×25 | **17.79×** |
| N=78125 (5^7) K=256 | 5×5×5×25×5×5 | 17.51× |
| N=65536 K=256 | 4×4×8×16×32 | 15.89× |
| N=131072 K=256 | 4×4×4×4×4×4×32 | 15.57× |
| N=100000 K=256 | 4×25×5×8×25 | 15.07× |

| Cell | Ratio (pre-wisdom) |
|------|------:|
| N=179 K=256 (Bluestein) | 0.92× (FFTW wins) |
| N=59 K=256 (Bluestein) | 0.93× (FFTW wins) |
| N=59 K=32 (Bluestein) | 0.96× (within noise) |

### DCT-II (REDFT10) — `bench_dct2_vs_fftw`

| N | K | vfft ns | fftw ns | ratio |
|--:|--:|--------:|--------:|------:|
| 8 | 1024 (JPEG) | 2,300 | 3,400 | **1.48×** |
| 8 | 4096 | 9,500 | 11,100 | 1.17× |
| 16 | 1024 | 12,400 | 39,200 | 3.16× |
| 32 | 1024 | 32,200 | 81,100 | 2.52× |
| 64 | 1024 | 71,200 | 173,800 | 2.44× |
| 128 | 256 | 28,900 | 88,300 | 3.06× |

### DCT-III (REDFT01) — `bench_dct3_vs_fftw`

| N | K | vfft ns | fftw ns | ratio |
|--:|--:|--------:|--------:|------:|
| 8 | 1024 (JPEG) | 2,500 | 2,900 | 1.16× |
| **8** | **4096** | **17,200** | **10,400** | **0.60× (FFTW wins)** |
| 16 | 1024 | 13,700 | 41,100 | 3.00× |
| 32 | 1024 | 34,100 | 84,800 | 2.49× |
| 64 | 1024 | 75,200 | 178,100 | 2.37× |
| 256 | 256 | 65,900 | 203,300 | 3.08× |
| 1024 | 256 | 416,000 | 1,495,500 | **3.59×** |

### DCT-IV (REDFT11) — `bench_dct4_vs_fftw`

| N | K | vfft ns | fftw ns | ratio |
|--:|--:|--------:|--------:|------:|
| 8 | 256 | 800 | 2,700 | 3.38× |
| 8 | 1024 | 4,300 | 9,400 | 2.19× |
| 8 | 4096 | 17,600 | 36,900 | 2.10× |
| 16 | 1024 | 8,900 | 35,900 | **4.03×** |
| 32 | 1024 | 28,300 | 74,200 | 2.62× |
| 64 | 1024 | 60,800 | 161,800 | 2.66× |
| 256 | 256 | 59,500 | 186,000 | 3.13× |
| 1024 | 256 | 354,200 | 1,482,100 | **4.18×** |

### DST-II / DST-III (RODFT10 / RODFT01) — `bench_dst23_vs_fftw`

| Variant | N | K | vfft ns | fftw ns | ratio |
|---------|--:|--:|--------:|--------:|------:|
| DST-II | 8 | 256 | 600 | 2,400 | **4.00×** |
| DST-II | 16 | 1024 | 16,100 | 38,900 | 2.42× |
| DST-II | 32 | 1024 | 39,100 | 78,500 | 2.01× |
| DST-II | 64 | 1024 | 90,800 | 173,600 | 1.91× |
| DST-II | 256 | 256 | 82,600 | 198,600 | 2.40× |
| DST-II | 1024 | 256 | 553,900 | 1,484,500 | 2.68× |
| DST-III | 8 | 256 | 700 | 2,900 | **4.14×** |
| DST-III | 16 | 1024 | 21,400 | 40,800 | 1.91× |
| DST-III | 32 | 1024 | 41,100 | 83,200 | 2.02× |
| DST-III | 64 | 1024 | 94,700 | 176,700 | 1.87× |
| DST-III | 256 | 256 | 84,300 | 207,100 | 2.46× |
| DST-III | 1024 | 256 | 544,900 | 1,507,000 | 2.77× |

### Headline (r2r vs FFTW3, T=1)

| Family | Ratio range | Cells | Wins |
|--------|:-----------:|:-----:|:----:|
| DCT-II | 1.17–3.16× | 6 | 6/6 |
| DCT-III | 0.60–3.59× | 7 | 6/7 |
| DCT-IV | 1.85–4.18× | 11 | 11/11 |
| DST-II | 1.91–4.00× | 6 | 6/6 |
| DST-III | 1.87–4.14× | 6 | 6/6 |
| DHT | ~1.9–2.8× (summary) | — | — |

## 5. Multi-threaded scaling

### DCT-II / DCT-III / DCT-IV / DST-II/III / DHT (wrapper MT, new in v1.0)

```
Transform   Cell           T=1 ns   T=2 (×)    T=4 (×)    T=8 (×)
──────────────────────────────────────────────────────────────────
DCT-II      N=256  K=1024   482000  1.04   1.95   2.60
DCT-IV      N=256  K=1024   452200  1.12   1.77   2.09
DST-II      N=256  K=1024   620900  1.17   2.06   2.49
DHT         N=256  K=1024   452900  0.97   1.55   1.85
DCT-II      N=1024 K=1024  2297700  1.08   1.55   2.35
DCT-IV      N=1024 K=1024  2682900  1.16   1.77   2.65
DST-II      N=1024 K=1024  2713900  0.97   1.41   2.11
DHT         N=1024 K=1024  2047300  0.88   1.23   1.67
DCT-II      N=4096 K=1024 13911400  1.11   1.65   2.11
DCT-IV      N=4096 K=1024 16838200  1.20   1.58   2.14
DST-II      N=4096 K=1024 19109400  1.13   1.62   2.20
DHT         N=4096 K=1024 13426100  1.06   1.49   1.83
DCT-II      N=4096 K=4096 58493200  1.12   1.61   2.14
DCT-IV      N=4096 K=4096 72842000  1.22   1.44   1.62
DST-II      N=4096 K=4096 80495400  1.13   1.63   2.20
DHT         N=4096 K=4096 59296500  1.06   1.55   1.87
```

### Why not 8× at T=8?

```
Pass 1: pre-permute / pre-twiddle    — bandwidth-bound
Pass 2: inner FFT (R2C or C2C)       — has its own MT
Pass 3: post-process / post-twiddle  — compute + memory mix
```

### Where the 8× comes back: v1.1 fused codelets

| Generation | Memory traffic / call | T=8 ceiling |
|-----------|----------------------|:-----------:|
| Pre-v1.0 (sequential wrappers) | 3 × N·K·16 bytes | ~1.4× |
| **v1.0 (parallel wrappers, current)** | **3 × N·K·16 bytes** | **~2.6×** |
| v1.1 (fused codelets) | 1 × N·K·16 bytes | ~5× projected |

## 6. Per-codelet performance (VTune-grade)

| Radix | Retiring (% of pipeline slots) | Bottleneck |
|------|:-----:|------|
| R=4  | 86% | compute-peak (port 0/1 at 96/91%) |
| R=8  | 72% | DFT-8 critical path dependency chains |
| R=10 | 63% | radix-5 + radix-2 FMA chains |
| R=11 | 59% | Winograd, machine-clears flagged |
| R=12 | 57% | radix-3 + radix-4 FMA chains |
| R=13 | 60% | Winograd + Sethi-Ullman |
| R=16 | 25% | store-bound + L1 latency (post-prefetch) |
| R=20 | 54% | radix-5 FMA chains |
| R=25 | 50% | hybrid compute/store |
| R=32 | 34% | L1 store-DTLB overflow (~80 pages) |
| R=64 | 27% | load + store DTLB overflow (~160 pages) |

## 7. Rank 4 to 7 — C2C, R2C and C2R vs MKL and FFTW (2026-11-22)

Transforms of rank 4 to 7 (branch `fftnd-rank4-7`, commit 048569b5): FP64, interleaved, natural order, out of
place, the estimate's plans (`VFFT_FLAG_ESTIMATE`: computed from formulas, nothing measured, no wisdom read).
The cells are the 88 shapes of [`tests/rank_n/`](../../tests/rank_n/README.md): 36 of rank 4, 21 of rank 5, 17 of
rank 6 and 14 of rank 7, from 128 points to 16.7 million; `class` is the cell file's (every extent a power of two;
extents 2^a x odd; odd extents; a prime above 47 on one axis). The ratio is comparator / ours, the worse of the two
order flips: MKL at the same thread count, FFTW 3.3.10 (FFTW_MEASURE) at one thread; `ours ns` is the one-thread
MKL run's faster reading. One thread is pinned to a P-core with its sibling held idle; the threads are the 8
P-cores. Runs `rank4_avx2_2026-11-22` .. `rank7_avx2_2026-11-22` in
[`tests/performance_results/`](../../tests/performance_results/README.md) (files `_r2c`, `_c2r` the real transforms,
`_k4`, `_k8` the batches, `_lm` lane-major, `_mt4`, `_mt8` the threads, `_fftw` against FFTW). The tables by rank
and class are on [rank4_7_FP64_14900KF.md](rank4_7_FP64_14900KF.md).

What serves: C2C is the rank-N tier (`il/rank3/fftnd_il.h`: the first axis as one column pass, the blocks behind
it through the plan one rank down); R2C and C2R are `il/rank3/fftnd_realn_il.h` (the blocks through the real plan
one rank down, then the first axis over the half spectrum). A contiguous batch is the queue over the plan of one
transform (`il/rank2/plane_queue.h`); a lane-major batch is its own door (`il/rank3/lm_batch3d_il.h`,
`lm_batch3dr_il.h`). On threads the blocks run whole per worker, or, where the blocks are few and large, as a
batch with all the threads on each block in turn.

### Rank 4 to 7 — C2C, one transform

```
                                              ------ vs MKL ------   FFTW
 shape              class      points    ours ns    T=1    T=4    T=8    T=1
 4x4x4x4            pow2          256        332  10.38   7.87   8.11   0.92
 8x8x8x8            pow2         4096       5123   3.60   2.15   2.49   0.83
 16x16x16x16        pow2        65536     108100   1.28   1.30   1.22   1.21
 32x32x32x32        pow2      1048576    2698475   1.15   1.31   1.29   1.29
 64x64x64x64        pow2     16777216   65293725   1.37   1.19   1.08   1.52
 16x16x16x32        pow2       131072     257213   1.15   1.23   1.18   1.18
 32x32x32x64        pow2      2097152    7230312   1.07   1.37   1.19   1.13
 64x16x16x16        pow2       262144     538087   1.31   1.55   1.48   1.39
 16x16x16x64        pow2       262144     580062   1.10   1.20   1.17   1.10
 256x8x8x8          pow2       131072     225107   2.90   2.45   2.10   1.50
 8x8x8x256          pow2       131072     213693   1.81   1.93   1.75   1.00
 2x64x64x64         pow2       524288    1310100   2.02   2.62   4.83   1.23
 4x32x32x32         pow2       131072     209693   1.97   1.91   1.76   1.15
 64x64x64x4         pow2      1048576    2742188   1.50   1.86   1.82   1.22
 128x128x8x8        pow2      1048576    2897788   2.04   2.37   2.10   1.40
 8x8x128x128        pow2      1048576    2735438   1.40   1.29   1.30   1.02
 12x12x12x12        2^a.odd     20736      24834   2.46   1.41   1.38   0.89
 24x24x24x24        2^a.odd    331776     994125   1.25   1.23   1.16   1.23
 48x48x48x48        2^a.odd   5308416   19506450   1.25   1.15   1.21   1.66
 20x20x20x20        2^a.odd    160000     415300   1.67   1.52   1.10   0.60
 10x12x14x16        2^a.odd     26880      32482   1.84   1.11   1.01   0.99
 40x30x20x10        2^a.odd    240000     556712   1.61   1.67   1.29   1.24
 96x24x12x6         2^a.odd    165888     336292   2.50   2.41   1.86   1.33
 6x12x24x96         2^a.odd    165888     353058   1.63   1.60   1.50   1.10
 9x9x9x9            odd          6561       9842   3.25   1.00   1.65   1.01
 15x15x15x15        odd         50625      98474   1.93   1.28   1.26   0.80
 25x25x25x25        odd        390625    1136513   1.18   1.09   0.92   0.85
 27x9x9x9           odd         19683      35137   1.86   0.91   1.31   1.42
 5x7x9x11           odd          3465       4813   3.46   1.73   3.13   0.97
 35x15x9x5          odd         23625      45223   3.30   2.26   2.49   1.27
 45x45x15x15        odd        455625    1162800   1.48   1.30   1.18   1.28
 53x16x16x16        prime      217088     619300   3.22   2.94   2.77   2.62
 16x53x16x16        prime      217088     670011   3.33   2.82   2.52   2.34
 16x16x16x53        prime      217088    1108967   1.92   1.89   1.62   1.27
 101x8x8x8          prime       51712     136492   3.79   2.84   2.37   2.93
 127x12x12x12       prime      219456     657211   2.33   2.09   1.85   2.12

 4x4x4x4x4          pow2         1024       1440  10.28   4.93   3.85   0.97
 8x8x8x8x8          pow2        32768      46510   3.59   3.10   3.13   0.95
 16x16x16x16x16     pow2      1048576    3200987   1.33   1.49   1.05   1.01
 32x16x16x16x16     pow2      2097152    7681263   1.36   1.50   1.17   1.13
 2x4x8x16x32        pow2        32768      43092   4.16   2.44   3.08   1.04
 32x16x8x4x2        pow2        32768      96882   7.98   6.32   4.87   0.77
 16x16x16x8x8       pow2       262144     601275   2.31   2.45   1.99   1.08
 4x4x4x4x256        pow2        65536      92743   3.74   3.32   2.23   1.08
 6x6x6x6x6          2^a.odd      7776      11959   4.70   2.93   2.65   0.88
 12x12x12x12x12     2^a.odd    248832     455050   2.30   2.34   2.86   0.90
 10x10x10x10x10     2^a.odd    100000     151679   3.31   3.28   2.61   1.01
 20x16x12x8x4       2^a.odd    122880     259712   3.96   3.88   4.70   0.93
 24x12x6x12x24      2^a.odd    497664    1102825   1.96   2.05   1.95   1.14
 5x5x5x5x5          odd          3125       5981   5.24   2.92   2.08   0.83
 9x9x9x9x9          odd         59049     104248   3.27   3.10   2.30   1.05
 15x9x7x5x3         odd         14175      34043   6.38   3.38   3.21   0.82
 3x5x7x9x11         odd         10395      15933   3.79   2.78   3.79   1.05
 15x15x15x15x15     odd        759375    1821463   2.12   1.94   1.80   0.87
 53x8x8x8x8         prime      217088     630811   2.39   2.04   1.88   2.83
 8x8x53x8x8         prime      217088     635911   2.20   2.26   3.01   2.34
 8x8x8x8x53         prime      217088     887922   1.23   1.18   1.34   1.47

 4x4x4x4x4x4        pow2         4096       7421   8.56   4.54   2.97   0.90
 8x8x8x8x8x8        pow2       262144     437937   3.66   3.67   4.76   0.97
 16x16x16x16x16x16  pow2     16777216   79608475   1.29   1.18   1.08   1.04
 2x4x2x4x2x4        pow2          512       1262  12.15   9.47   9.49   0.78
 4x4x4x8x8x8        pow2        32768      45084   5.21   2.76   3.78   1.09
 8x8x8x4x4x4        pow2        32768      66257   6.85   5.05   4.69   0.83
 16x4x4x4x4x16      pow2        65536     111683   4.57   4.58   4.43   1.14
 6x6x6x6x6x6        2^a.odd     46656      79800   4.66   4.47   3.90   0.92
 10x10x10x10x10x10  2^a.odd   1000000    2115663   2.92   3.12   3.45   0.97
 12x10x8x6x4x2      2^a.odd     46080     145781   7.89   7.72   6.19   0.70
 2x4x6x8x10x12      2^a.odd     46080      68707   5.04   3.10   3.01   1.00
 3x3x3x3x3x3        odd           729       2141   8.59   4.74   4.62   0.73
 5x5x5x5x5x5        odd         15625      32858   5.11   2.71   4.07   0.89
 9x9x9x9x9x9        odd        531441    1115175   3.28   3.14   3.09   1.03
 3x5x7x7x5x3        odd         11025      26949   6.20   3.29   5.16   0.84
 53x4x4x4x4x4       prime       54272     172528   5.14   4.40   5.03   2.29
 4x4x4x4x4x53       prime       54272     239433   1.85   1.87   1.65   1.41

 2x2x2x2x2x2x2      pow2          128        892   9.30   7.46   7.75   0.48
 4x4x4x4x4x4x4      pow2        16384      31845   8.37   5.03   5.83   0.90
 8x8x8x8x8x8x8      pow2      2097152    5731575   3.10   2.78   2.03   1.09
 4x4x4x4x8x8x8      pow2       131072     221433   5.07   4.85   5.05   0.99
 8x8x8x8x8x8x4      pow2      1048576    2306838   4.38   4.30   3.85   1.06
 2x4x8x2x4x8x2      pow2         8192      18530   8.65   5.93   4.68   0.84
 6x6x6x6x6x6x6      2^a.odd    279936     588812   4.25   4.38   3.30   0.88
 2x3x4x5x6x7x8      2^a.odd     40320      69378   5.70   3.47   4.42   0.99
 10x8x6x4x6x8x10    2^a.odd    921600    1951550   3.40   3.52   3.57   0.94
 3x3x3x3x3x3x3      odd          2187       7288   7.96   3.59   3.56   0.73
 5x5x5x5x5x5x5      odd         78125     179624   5.04   4.87   3.76   0.93
 3x5x7x3x5x7x3      odd         33075      74530   6.08   3.36   5.63   0.96
 53x2x2x2x2x2x2     prime        3392      28764   7.30   6.74   5.80   1.03
 2x2x2x2x2x2x53     prime        3392      14590   4.02   2.69   2.56   1.58
```

### Rank 4 to 7 — R2C, one transform

```
                                              ------ vs MKL ------   FFTW
 shape              class      points    ours ns    T=1    T=4    T=8    T=1
 4x4x4x4            pow2          256        246  23.76  13.76  13.33   0.95
 8x8x8x8            pow2         4096       2466  11.38   2.87   2.99   1.43
 16x16x16x16        pow2        65536      55041   3.41   3.15   2.85   1.39
 32x32x32x32        pow2      1048576    1332625   1.76   1.61   1.55   1.23
 64x64x64x64        pow2     16777216   39646213   1.30   1.06   1.03   1.01
 16x16x16x32        pow2       131072     127713   2.34   2.05   2.20   1.15
 32x32x32x64        pow2      2097152    2701813   1.61   1.67   1.34   1.26
 64x16x16x16        pow2       262144     256247   2.84   2.70   2.23   1.53
 16x16x16x64        pow2       262144     271647   1.79   1.66   1.41   1.22
 256x8x8x8          pow2       131072     147730   5.42   3.91   2.80   1.39
 8x8x8x256          pow2       131072      95350   2.41   1.70   1.70   1.14
 2x64x64x64         pow2       524288     705913   2.33   2.53   2.35   0.95
 4x32x32x32         pow2       131072     123877   2.94   2.26   2.34   1.00
 64x64x64x4         pow2      1048576    2799700   2.46   2.24   2.44   1.03
 128x128x8x8        pow2      1048576    1598975   3.69   3.08   3.14   1.29
 8x8x128x128        pow2      1048576    1074338   1.96   1.40   1.43   0.79
 12x12x12x12        2^a.odd     20736      14887   5.45   3.52   2.66   1.33
 24x24x24x24        2^a.odd    331776     543125   2.12   2.10   1.66   1.44
 48x48x48x48        2^a.odd   5308416   10019062   1.82   1.50   1.19   1.61
 20x20x20x20        2^a.odd    160000     295733   1.94   1.81   1.36   0.64
 10x12x14x16        2^a.odd     26880      20232   4.53   2.67   2.54   1.30
 40x30x20x10        2^a.odd    240000     296244   3.08   2.56   2.01   1.61
 96x24x12x6         2^a.odd    165888     238783   3.73   3.30   3.43   1.46
 6x12x24x96         2^a.odd    165888     166479   2.48   2.04   1.82   1.29
 9x9x9x9            odd          6561       9310   4.34   2.35   2.10   0.75
 15x15x15x15        odd         50625      92772   1.60   1.31   1.02   0.55
 25x25x25x25        odd        390625     928150   1.50   1.33   1.24   0.72
 27x9x9x9           odd         19683      33931   3.38   1.91   2.00   0.96
 5x7x9x11           odd          3465       4543   4.76   2.34   2.65   0.71
 35x15x9x5          odd         23625      51145   3.78   2.52   1.96   0.75
 45x45x15x15        odd        455625     933475   1.55   1.60   1.80   1.06
 53x16x16x16        prime      217088     320761   4.91   4.20   3.06   2.69
 16x53x16x16        prime      217088     340589   4.46   3.82   2.87   2.54
 16x16x16x53        prime      217088     597306   3.29   2.68   2.45   3.04
 101x8x8x8          prime       51712      82714   5.79   4.19   3.10   3.03
 127x12x12x12       prime      219456     372161   3.64   3.51   3.06   2.36

 4x4x4x4x4          pow2         1024       1075  27.58   9.57   9.52   0.96
 8x8x8x8x8          pow2        32768      23218  12.03   5.84   4.95   1.59
 16x16x16x16x16     pow2      1048576    1352075   2.93   2.53   3.61   1.51
 32x16x16x16x16     pow2      2097152    3233075   2.60   2.20   2.45   1.40
 2x4x8x16x32        pow2        32768      26592   6.89   3.08   3.08   1.13
 32x16x8x4x2        pow2        32768     134192   7.64   6.26   5.44   0.53
 16x16x16x8x8       pow2       262144     352500   5.24   4.25   4.05   1.30
 4x4x4x4x256        pow2        65536      50125   4.23   2.43   2.48   1.15
 6x6x6x6x6          2^a.odd      7776       7389  13.15   5.73   3.89   1.13
 12x12x12x12x12     2^a.odd    248832     218725   5.71   3.57   2.92   1.42
 10x10x10x10x10     2^a.odd    100000      87177   6.71   4.83   3.96   1.28
 20x16x12x8x4       2^a.odd    122880     196747   8.20   7.01   6.86   1.14
 24x12x6x12x24      2^a.odd    497664     653725   3.28   2.62   2.42   1.35
 5x5x5x5x5          odd          3125       5935  10.41   6.00   4.43   0.54
 9x9x9x9x9          odd         59049      91933   5.00   3.36   3.30   0.80
 15x9x7x5x3         odd         14175      32668   8.99   5.58   4.73   0.59
 3x5x7x9x11         odd         10395      14706   6.79   2.92   3.06   0.78
 15x15x15x15x15     odd        759375    1525738   1.83   1.30   1.31   0.72
 53x8x8x8x8         prime      217088     360689   7.65   6.48   5.16   2.53
 8x8x53x8x8         prime      217088     373194   7.25   5.36   4.31   2.60
 8x8x8x8x53         prime      217088     595989   3.63   3.07   2.65   3.00

 4x4x4x4x4x4        pow2         4096       4757  30.23   9.90   9.41   1.23
 8x8x8x8x8x8        pow2       262144     223993  12.13   8.53   6.52   1.77
 16x16x16x16x16x16  pow2     16777216   47708500   1.94   1.12   0.99   1.17
 2x4x2x4x2x4        pow2          512        981  29.25  17.62  18.47   0.69
 4x4x4x8x8x8        pow2        32768      25585  19.04   9.94   8.57   1.56
 8x8x8x4x4x4        pow2        32768      40024  22.04  12.44  10.14   1.20
 16x4x4x4x4x16      pow2        65536      61313  10.34   9.21   6.81   1.41
 6x6x6x6x6x6        2^a.odd     46656      49796  14.18   8.14   5.89   1.14
 10x10x10x10x10x10  2^a.odd   1000000    1076387   6.44   4.98   4.37   1.43
 12x10x8x6x4x2      2^a.odd     46080     191064   9.81   8.08   6.29   0.48
 2x4x6x8x10x12      2^a.odd     46080      40762  14.89   6.41   6.58   1.33
 3x3x3x3x3x3        odd           729       2056  18.80   7.86   7.52   0.47
 5x5x5x5x5x5        odd         15625      31715  11.75   8.06   4.51   0.63
 9x9x9x9x9x9        odd        531441     921763   5.43   4.75   4.03   0.92
 3x5x7x7x5x3        odd         11025      24569  15.19  10.20   8.81   0.63
 53x4x4x4x4x4       prime       54272     125696  15.93  12.75  10.94   2.40
 4x4x4x4x4x53       prime       54272     172170   4.09   3.08   3.23   2.58

 2x2x2x2x2x2x2      pow2          128       1124  14.99   9.71   9.50   0.28
 4x4x4x4x4x4x4      pow2        16384      21023  31.95  17.93  14.05   1.27
 8x8x8x8x8x8x8      pow2      2097152    2482250  10.32   7.21   8.87   1.67
 4x4x4x4x8x8x8      pow2       131072     117327  20.20  14.56  14.30   1.54
 8x8x8x8x8x8x4      pow2      1048576    1320100  17.36  12.49  13.95   1.67
 2x4x8x2x4x8x2      pow2         8192      25527  23.31  10.49  10.48   0.58
 6x6x6x6x6x6x6      2^a.odd    279936     343157  14.37  12.20   9.39   1.41
 2x3x4x5x6x7x8      2^a.odd     40320      44516  21.43  10.43  10.06   1.29
 10x8x6x4x6x8x10    2^a.odd    921600     882725  12.08   9.20   8.88   1.83
 3x3x3x3x3x3x3      odd          2187       6328  21.14   7.67   7.42   0.49
 5x5x5x5x5x5x5      odd         78125     166888  12.91  11.90   8.54   0.66
 3x5x7x3x5x7x3      odd         33075      71871  19.13   8.05  10.59   0.67
 53x2x2x2x2x2x2     prime        3392      34820  11.69   9.84   9.41   0.75
 2x2x2x2x2x2x53     prime        3392      13554   5.30   3.01   3.03   2.08
```

### Rank 4 to 7 — C2R, one transform

```
                                              ------ vs MKL ------   FFTW
 shape              class      points    ours ns    T=1    T=4    T=8    T=1
 4x4x4x4            pow2          256        255  21.27  12.96  11.89   0.87
 8x8x8x8            pow2         4096       2774   8.81   4.80   4.04   1.05
 16x16x16x16        pow2        65536      60133   3.13   2.75   2.34   1.13
 32x32x32x32        pow2      1048576    1319913   2.12   1.84   1.92   1.05
 64x64x64x64        pow2     16777216   38160263   2.09   2.22   1.97   1.07
 16x16x16x32        pow2       131072     135910   2.47   2.24   2.34   1.10
 32x32x32x64        pow2      2097152    3310138   1.65   1.57   1.30   0.89
 64x16x16x16        pow2       262144     285373   2.69   2.74   2.25   1.24
 16x16x16x64        pow2       262144     277120   2.13   1.88   2.38   1.11
 256x8x8x8          pow2       131072     167400   4.38   3.70   3.23   0.99
 8x8x8x256          pow2       131072     123190   2.31   1.97   2.10   0.94
 2x64x64x64         pow2       524288     674425   2.73   1.96   2.41   0.96
 4x32x32x32         pow2       131072     130990   3.13   2.83   3.22   0.95
 64x64x64x4         pow2      1048576    2105837   3.24   3.09   3.06   1.02
 128x128x8x8        pow2      1048576    1608525   3.23   2.73   2.85   1.02
 8x8x128x128        pow2      1048576    1294600   1.88   1.61   1.40   0.77
 12x12x12x12        2^a.odd     20736      15276   5.12   3.36   4.71   1.12
 24x24x24x24        2^a.odd    331776     506025   2.39   1.74   1.81   1.54
 48x48x48x48        2^a.odd   5308416   10599225   1.98   1.48   1.34   1.54
 20x20x20x20        2^a.odd    160000     311075   1.88   1.72   2.34   0.54
 10x12x14x16        2^a.odd     26880      22650   4.17   3.37   4.07   1.02
 40x30x20x10        2^a.odd    240000     355056   2.65   2.40   1.91   1.17
 96x24x12x6         2^a.odd    165888     239192   3.72   3.43   2.77   1.37
 6x12x24x96         2^a.odd    165888     183042   2.58   2.30   2.63   1.07
 9x9x9x9            odd          6561      14155   2.49   2.27   2.64   0.43
 15x15x15x15        odd         50625     125997   1.11   0.82   0.93   0.37
 25x25x25x25        odd        390625     992480   1.41   1.29   1.28   0.59
 27x9x9x9           odd         19683      45607   2.23   1.62   2.33   0.64
 5x7x9x11           odd          3465       8372   2.43   2.44   2.78   0.38
 35x15x9x5          odd         23625      88531   1.76   1.53   1.89   0.42
 45x45x15x15        odd        455625    1271762   1.10   1.09   1.48   0.71
 53x16x16x16        prime      217088     361761   4.40   4.02   3.52   2.35
 16x53x16x16        prime      217088     370194   4.24   3.61   3.14   2.16
 16x16x16x53        prime      217088     915017   2.23   2.09   1.74   1.86
 101x8x8x8          prime       51712      81683   5.47   4.13   3.47   2.91
 127x12x12x12       prime      219456     394472   3.61   3.03   3.21   1.94

 4x4x4x4x4          pow2         1024       1116  24.34   9.25   9.19   0.90
 8x8x8x8x8          pow2        32768      29859   8.27   5.84   6.94   0.99
 16x16x16x16x16     pow2      1048576    1618825   2.54   2.41   3.26   0.96
 32x16x16x16x16     pow2      2097152    4392750   2.09   1.66   1.61   0.92
 2x4x8x16x32        pow2        32768      31640   6.20   2.76   3.19   0.95
 32x16x8x4x2        pow2        32768     145151   5.41   4.97   3.63   0.43
 16x16x16x8x8       pow2       262144     359047   4.45   4.04   3.86   1.03
 4x4x4x4x256        pow2        65536      64970   3.33   3.65   2.81   0.92
 6x6x6x6x6          2^a.odd      7776       8358  10.88   6.70   6.26   0.91
 12x12x12x12x12     2^a.odd    248832     255019   4.54   3.52   3.72   0.99
 10x10x10x10x10     2^a.odd    100000      98949   5.52   5.00   4.29   0.91
 20x16x12x8x4       2^a.odd    122880     214556   6.77   6.51   8.43   0.87
 24x12x6x12x24      2^a.odd    497664     678337   3.33   2.87   2.86   1.33
 5x5x5x5x5          odd          3125      11857   4.54   4.16   4.05   0.26
 9x9x9x9x9          odd         59049     144112   2.82   2.77   3.56   0.47
 15x9x7x5x3         odd         14175      57061   4.52   4.58   4.15   0.30
 3x5x7x9x11         odd         10395      27868   3.46   3.70   3.44   0.40
 15x15x15x15x15     odd        759375    2156100   1.27   0.95   1.00   0.39
 53x8x8x8x8         prime      217088     412183   6.39   5.48   5.34   2.31
 8x8x53x8x8         prime      217088     425578   5.98   5.34   4.40   2.04
 8x8x8x8x53         prime      217088     929211   2.40   2.13   2.05   2.01

 4x4x4x4x4x4        pow2         4096       5812  22.82  12.37  12.71   0.80
 8x8x8x8x8x8        pow2       262144     330353   7.46   5.94   7.08   0.93
 16x16x16x16x16x16  pow2     16777216   49584513   2.30   1.52   1.28   1.04
 2x4x2x4x2x4        pow2          512        975  28.02  17.14  18.05   0.68
 4x4x4x8x8x8        pow2        32768      34617  13.61   9.35  10.53   0.93
 8x8x8x4x4x4        pow2        32768      50386  15.27  11.29   9.55   0.80
 16x4x4x4x4x16      pow2        65536      73456   7.91   7.90   9.02   1.09
 6x6x6x6x6x6        2^a.odd     46656      59918  11.15   7.89   6.81   0.85
 10x10x10x10x10x10  2^a.odd   1000000    1374975   5.02   3.55   4.62   0.80
 12x10x8x6x4x2      2^a.odd     46080     226224   7.09   6.25   6.23   0.37
 2x4x6x8x10x12      2^a.odd     46080      48701  12.52   5.39   4.33   0.98
 3x3x3x3x3x3        odd           729       3197  11.22   5.09   5.03   0.29
 5x5x5x5x5x5        odd         15625      64405   5.17   5.29   4.89   0.28
 9x9x9x9x9x9        odd        531441    1461150   3.14   3.05   2.77   0.50
 3x5x7x7x5x3        odd         11025      48539   7.12   6.94   6.61   0.29
 53x4x4x4x4x4       prime       54272     130834  13.75  10.98  15.70   2.18
 4x4x4x4x4x53       prime       54272     215373   3.09   2.62   2.69   1.89

 2x2x2x2x2x2x2      pow2          128       1261  12.94   9.44   9.27   0.25
 4x4x4x4x4x4x4      pow2        16384      26959  23.05  17.17  14.60   0.81
 8x8x8x8x8x8x8      pow2      2097152    4460037   5.22   3.52   2.67   0.90
 4x4x4x4x8x8x8      pow2       131072     184757  12.49  11.92  11.57   0.76
 8x8x8x8x8x8x4      pow2      1048576    2206013   9.54   7.88   7.84   0.77
 2x4x8x2x4x8x2      pow2         8192      32083  18.36   8.25   8.21   0.42
 6x6x6x6x6x6x6      2^a.odd    279936     463650  10.05   8.98   8.07   0.86
 2x3x4x5x6x7x8      2^a.odd     40320      63310  15.03   7.13   6.38   0.78
 10x8x6x4x6x8x10    2^a.odd    921600    1411125   7.33   5.84   7.25   0.85
 3x3x3x3x3x3x3      odd          2187      11071  11.58   4.67   4.62   0.28
 5x5x5x5x5x5x5      odd         78125     348531   5.73   5.70   5.30   0.29
 3x5x7x3x5x7x3      odd         33075     146741   9.11   9.19   8.64   0.31
 53x2x2x2x2x2x2     prime        3392      38752   9.83  14.47  18.80   0.68
 2x2x2x2x2x2x53     prime        3392      15220   4.30   2.71   2.68   1.61
```

### Rank 4 to 7 — batches of 4 and 8 transforms vs MKL's batch on the same layout

K transforms a plan (`howmany` = K): contiguous, one transform after another (`VFFT_BATCH_CONTIGUOUS`), or
lane-major, the transforms side by side element by element (`VFFT_BATCH_LANE_MAJOR`); MKL runs its batch on the
same layout (NUMBER_OF_TRANSFORMS = K with the layout's strides and distances). At 1 and 8 threads. A batch whose
K transforms hold more than 2^24 points is not timed (`-`); a lane-major real batch serves an even last extent
of at least 4, so the other shapes have no lane-major real cell.

C2C:

```
                              ------- contiguous -------   ------- lane-major -------
                               K = 4         K = 8          K = 4         K = 8
 shape              class      T=1    T=8    T=1    T=8     T=1    T=8    T=1    T=8
 4x4x4x4            pow2       9.66   3.55   8.67   2.67   17.93  14.41  20.24   7.80
 8x8x8x8            pow2       3.88   3.04   3.63   3.25    8.58  19.31   8.73  19.38
 16x16x16x16        pow2       1.33   1.98   1.33   1.05    3.91   4.69   5.00   6.99
 32x32x32x32        pow2       1.21   1.33   1.25   1.59    3.09   2.98   5.22   4.34
 16x16x16x32        pow2       1.15   1.16   1.09   1.10    3.60   4.32   3.94   4.77
 32x32x32x64        pow2       1.15   1.38   1.16   1.35    3.28   2.61   5.04   4.02
 64x16x16x16        pow2       1.22   1.45   1.32   1.03    4.02   5.52   6.14   6.06
 16x16x16x64        pow2       1.00   1.19   1.09   0.96    2.65   3.36   4.00   2.82
 256x8x8x8          pow2       2.87   3.47   2.60   2.21    5.00   6.57   5.89   8.88
 8x8x8x256          pow2       1.80   1.93   1.83   1.54    5.19   4.71   7.23   6.38
 2x64x64x64         pow2       1.79   3.62   1.75   1.28    3.74   1.84   5.74   3.08
 4x32x32x32         pow2       1.85   3.61   1.84   1.73    3.38   3.75   5.54   4.68
 64x64x64x4         pow2       1.33   1.28   1.33   1.56    3.31   3.90   5.75   5.89
 128x128x8x8        pow2       1.89   1.47   1.88   1.66    4.00   4.65   6.33   6.79
 8x8x128x128        pow2       1.36   0.98   1.36   1.31    4.68   3.67   8.05   4.90
 12x12x12x12        2^a.odd    2.57   1.76   2.38   1.54    5.09   4.45   6.91   6.65
 24x24x24x24        2^a.odd    1.10   1.04   1.16   0.97    2.92   2.97   4.35   3.72
 20x20x20x20        2^a.odd    1.60   1.31   1.43   1.06    3.04   3.37   4.11   4.77
 10x12x14x16        2^a.odd    1.73   1.60   1.77   1.73    5.64   5.23   7.38   6.88
 40x30x20x10        2^a.odd    1.53   1.36   1.49   1.00    3.23   4.30   5.19   4.96
 96x24x12x6         2^a.odd    2.41   2.13   2.03   1.53    3.67   4.40   4.99   6.05
 6x12x24x96         2^a.odd    1.69   2.00   1.74   1.16    4.12   4.55   6.52   5.54
 9x9x9x9            odd        3.27   1.89   3.16   1.74    7.40  13.59   8.37  17.19
 15x15x15x15        odd        2.04   1.63   2.03   1.30    5.08   2.80   7.04   4.27
 25x25x25x25        odd        1.13   1.02   1.22   1.03    3.06   2.93   4.46   4.20
 27x9x9x9           odd        1.86   1.82   1.89   1.51    5.04   7.11   6.77   7.96
 5x7x9x11           odd        3.38   2.25   3.31   1.49    6.60  13.02   7.93  15.05
 35x15x9x5          odd        3.24   3.47   3.20   2.33    5.29   5.17   6.99   7.22
 45x45x15x15        odd        1.39   1.19   1.38   1.21    3.47   3.09   4.86   5.17
 53x16x16x16        prime      2.91   2.40   2.39   1.97    3.43   3.07   4.95   4.77
 16x53x16x16        prime      3.22   2.91   2.88   2.31    2.87   3.19   4.45   4.70
 16x16x16x53        prime      1.88   1.74   1.75   1.54    1.83   1.88   3.08   2.60
 101x8x8x8          prime      3.61   2.77   3.67   2.59    5.86   6.66   7.53   6.41
 127x12x12x12       prime      2.06   1.71   1.96   1.26    3.78   4.42   6.44   5.58

 4x4x4x4x4          pow2       8.63   4.15   8.64   3.61   14.08  17.97  17.70  13.78
 8x8x8x8x8          pow2       3.89   5.07   3.80   3.30    7.88   5.55  10.81   8.11
 16x16x16x16x16     pow2       1.26   1.17   1.26   1.72    3.38   2.71   5.51   4.16
 32x16x16x16x16     pow2       1.32   1.30   1.32   1.42    3.67   3.34   6.00   4.96
 2x4x8x16x32        pow2       3.77  11.06   3.78   3.44    6.93   3.84   7.29   3.64
 32x16x8x4x2        pow2       7.73   6.04   7.68   6.42   10.66   8.64  14.90  12.94
 16x16x16x8x8       pow2       2.13   2.39   1.92   1.54    3.49   4.28   5.73   4.46
 4x4x4x4x256        pow2       3.55   6.59   3.55   3.00    6.42   6.27   7.69   7.82
 6x6x6x6x6          2^a.odd    4.70   4.17   4.64   3.06    8.64  22.55  11.01  21.06
 12x12x12x12x12     2^a.odd    2.39   2.89   2.14   1.29    5.99   4.95  11.51   7.70
 10x10x10x10x10     2^a.odd    3.15   4.44   3.11   2.43    7.10   7.03  10.73   8.79
 20x16x12x8x4       2^a.odd    3.91   3.95   3.56   2.99    6.48   5.72   6.74   8.69
 24x12x6x12x24      2^a.odd    1.57   1.45   1.49   1.56    4.71   4.81   7.37   8.78
 5x5x5x5x5          odd        5.06   3.75   5.07   3.90    9.76  19.37  12.94  19.98
 9x9x9x9x9          odd        3.30   6.36   3.32   2.63    7.26   6.85  10.16   8.64
 15x9x7x5x3         odd        6.29   6.82   6.19   4.08   11.13  10.85  15.06   8.01
 3x5x7x9x11         odd        3.71   5.05   3.56   2.88    6.85   7.40   8.41   7.95
 15x15x15x15x15     odd        1.92   1.34   1.86   1.53    6.34   4.42   9.38   7.77
 53x8x8x8x8         prime      2.19   1.87   1.88   1.36    4.86   4.56   7.09   5.52
 8x8x53x8x8         prime      2.17   1.99   1.93   1.33    4.50   3.93   7.76   5.08
 8x8x8x8x53         prime      1.12   1.07   1.09   0.95    3.08   2.39   6.05   4.74

 4x4x4x4x4x4        pow2       8.70   7.34   8.51   4.77   13.62  32.46  17.19  28.16
 8x8x8x8x8x8        pow2       3.34   3.11   3.00   1.89    8.26   6.34  13.78   7.83
 2x4x2x4x2x4        pow2      10.63   5.72  10.77   6.61   19.57  21.50  25.82  14.32
 4x4x4x8x8x8        pow2       4.97   8.47   4.98   3.67    8.69   8.07  12.37  10.02
 8x8x8x4x4x4        pow2       7.17   5.94   7.17   5.04   11.66   7.28  15.73  12.87
 16x4x4x4x4x16      pow2       4.32   5.35   4.25   3.62    7.97   8.56   9.91  11.84
 6x6x6x6x6x6        2^a.odd    4.37   4.76   4.35   3.59    7.94   5.84  12.41   8.43
 10x10x10x10x10x10  2^a.odd    2.33   1.85   2.25   1.80    7.62   7.08  11.79  10.29
 12x10x8x6x4x2      2^a.odd    7.98   8.41   7.97   5.81   13.65   9.61  19.08  14.71
 2x4x6x8x10x12      2^a.odd    4.74  13.65   4.75   3.84    7.87   3.62  10.26   4.74
 3x3x3x3x3x3        odd        7.65   3.49   7.67   3.27   16.17  18.48  21.58  14.39
 5x5x5x5x5x5        odd        5.14   4.38   5.01   4.29    9.50   6.21  12.43   9.78
 9x9x9x9x9x9        odd        2.81   2.74   2.57   1.67    7.84   6.62  12.22  11.42
 3x5x7x7x5x3        odd        6.07   7.92   5.87   4.35   11.02   8.15  14.28  13.98
 53x4x4x4x4x4       prime      4.84   3.87   4.81   3.43    8.05   6.86  10.12   9.77
 4x4x4x4x4x53       prime      1.96   3.71   1.87   1.59    3.19   3.68   5.94   5.57

 2x2x2x2x2x2x2      pow2       9.12   2.62   8.96   3.99   26.39  27.84  42.61  22.81
 4x4x4x4x4x4x4      pow2       8.53   9.67   8.12   5.67   13.17   9.40  16.08  12.87
 8x8x8x8x8x8x8      pow2       3.02   1.39   3.04   2.11    8.87   8.08  14.57   9.20
 4x4x4x4x8x8x8      pow2       4.96   8.42   4.60   3.82    8.97   8.71  12.65  11.39
 8x8x8x8x8x8x4      pow2       3.62   1.71   3.37   2.52    9.30   7.55  14.57  10.62
 2x4x8x2x4x8x2      pow2       8.71   8.20   8.64   6.01   12.90  13.27  17.08  10.49
 6x6x6x6x6x6x6      2^a.odd    3.77   4.73   3.25   1.93    8.22   7.99  14.01  10.49
 2x3x4x5x6x7x8      2^a.odd    5.31  15.32   5.28   3.91    9.03   4.22  11.88   5.30
 10x8x6x4x6x8x10    2^a.odd    2.70   2.09   2.65   2.15    9.66   8.50  14.94  11.94
 3x3x3x3x3x3x3      odd        7.73   6.03   7.82   3.77   15.62  23.13  20.44  16.30
 5x5x5x5x5x5x5      odd        4.93   5.52   4.88   3.64    9.45   8.37  14.03  10.14
 3x5x7x3x5x7x3      odd        5.71   8.80   5.60   4.07    9.64   9.86  14.26  13.70
 53x2x2x2x2x2x2     prime      6.72   5.29   7.19   5.50   16.30  18.19  21.43  22.83
 2x2x2x2x2x2x53     prime      4.37  12.57   4.13   2.61    5.70   4.37   6.07   5.43
```

R2C:

```
                              ------- contiguous -------   ------- lane-major -------
                               K = 4         K = 8          K = 4         K = 8
 shape              class      T=1    T=8    T=1    T=8     T=1    T=8    T=1    T=8
 4x4x4x4            pow2      23.50   6.74  23.22   5.24   27.35  20.28  39.00  11.79
 8x8x8x8            pow2      11.39   5.50  11.25   6.46   14.31  16.20  15.47  11.10
 16x16x16x16        pow2       3.40   3.37   3.36   2.68    5.06   8.36   6.26   9.27
 32x32x32x32        pow2       1.65   2.04   1.59   1.41    4.15   5.90   6.19   3.07
 16x16x16x32        pow2       2.30   2.74   2.27   2.59    4.28   8.83   5.54   6.83
 32x32x32x64        pow2       1.64   1.45   1.63   1.50    3.89   3.33   5.38   2.19
 64x16x16x16        pow2       2.83   4.16   2.48   2.10    4.78   8.48   6.01   7.12
 16x16x16x64        pow2       1.77   2.69   1.81   1.40    4.20   6.66   4.99   5.45
 256x8x8x8          pow2       5.28   4.94   5.31   4.79    7.83  13.72   8.65   9.62
 8x8x8x256          pow2       2.27   2.06   2.30   2.67    6.18   9.67   8.35   7.29
 2x64x64x64         pow2       2.50   2.08   2.10   1.02    4.16   1.22   5.15   1.03
 4x32x32x32         pow2       2.83   2.10   2.83   3.27    4.89   5.60   6.23   4.11
 64x64x64x4         pow2       2.16   2.87   2.12   1.87    5.64   8.99   7.18   4.51
 128x128x8x8        pow2       2.80   3.41   2.70   1.99    5.75   9.15   8.30   5.14
 8x8x128x128        pow2       1.47   2.10   1.45   1.45    4.45   7.81   6.18   2.99
 12x12x12x12        2^a.odd    5.50   4.03   5.46   6.94    8.45   7.25   9.01   7.73
 24x24x24x24        2^a.odd    2.04   2.97   2.04   1.56    4.48   9.14   6.30   6.58
 20x20x20x20        2^a.odd    1.93   2.23   1.94   1.55    4.81   7.54   5.72   6.76
 10x12x14x16        2^a.odd    4.50   3.81   4.40   3.59    8.62   8.15   9.29   7.85
 40x30x20x10        2^a.odd    2.97   4.16   2.82   2.08    5.03   9.63   6.56   7.85
 96x24x12x6         2^a.odd    3.73   4.65   3.37   3.54    5.74  10.74   6.19   6.74
 6x12x24x96         2^a.odd    2.52   2.74   2.43   2.31    4.95   6.12   6.58   5.28
 9x9x9x9            odd        4.41   3.20   4.40   3.01       -      -      -      -
 15x15x15x15        odd        1.66   1.67   1.66   1.38       -      -      -      -
 25x25x25x25        odd        1.49   2.28   1.49   1.12       -      -      -      -
 27x9x9x9           odd        3.37   2.81   3.31   2.56       -      -      -      -
 5x7x9x11           odd        4.75   2.63   4.72   1.99       -      -      -      -
 35x15x9x5          odd        3.74   3.80   3.69   2.81       -      -      -      -
 45x45x15x15        odd        1.58   2.07   1.64   1.45       -      -      -      -
 53x16x16x16        prime      4.89   6.11   4.74   4.31    5.83   9.74   6.49   6.93
 16x53x16x16        prime      3.69   5.30   4.32   4.23    6.19  10.09   6.78   7.60
 16x16x16x53        prime      3.27   4.66   3.20   2.90       -      -      -      -
 101x8x8x8          prime      5.75   5.97   5.72   5.22    7.46  12.95   8.06   9.35
 127x12x12x12       prime      3.60   4.96   3.44   2.94    5.08   9.32   5.75   6.44

 4x4x4x4x4          pow2      26.99  13.44  26.93  11.91   30.62  16.58  37.71   9.46
 8x8x8x8x8          pow2      12.02  12.47  12.00  11.07   14.13  16.30  14.87  14.68
 16x16x16x16x16     pow2       2.31   3.10   2.15   1.75    4.18   4.35   6.58   2.95
 32x16x16x16x16     pow2       2.13   2.44   2.10   1.71    4.27   3.77   7.09   3.01
 2x4x8x16x32        pow2       6.71   6.02   6.35   5.33   10.89   3.85  12.04   3.33
 32x16x8x4x2        pow2       7.37   9.04   7.33   6.23       -      -      -      -
 16x16x16x8x8       pow2       5.18   7.37   4.34   4.20    7.01  13.54   6.21   7.45
 4x4x4x4x256        pow2       3.91   2.42   3.83   2.75    8.23   7.67  10.04   7.15
 6x6x6x6x6          2^a.odd   13.12   8.05  13.25   6.53   16.98  16.15  17.61  10.88
 12x12x12x12x12     2^a.odd    5.68   4.65   5.21   2.36    7.66   8.92   8.59   7.40
 10x10x10x10x10     2^a.odd    6.52   5.48   6.45   7.22    9.65  10.64  11.34   7.97
 20x16x12x8x4       2^a.odd    8.39   9.98   8.04   6.74    9.61  15.41   9.48  10.72
 24x12x6x12x24      2^a.odd    3.28   4.39   2.80   1.72    5.97  12.37   9.84  10.30
 5x5x5x5x5          odd       10.06   7.94  10.21   5.28       -      -      -      -
 9x9x9x9x9          odd        5.07   3.56   4.92   5.35       -      -      -      -
 15x9x7x5x3         odd        9.22   9.03   9.20   6.53       -      -      -      -
 3x5x7x9x11         odd        6.90   4.24   6.83   5.08       -      -      -      -
 15x15x15x15x15     odd        1.90   2.37   1.93   1.48       -      -      -      -
 53x8x8x8x8         prime      6.31  11.04   7.35   5.18    9.09  15.30   8.90  11.06
 8x8x53x8x8         prime      7.21   9.11   6.06   4.71    8.59  12.44   8.60   9.23
 8x8x8x8x53         prime      3.25   1.10   3.23   3.24       -      -      -      -

 4x4x4x4x4x4        pow2      30.09  22.26  29.89  19.71   32.29  21.10  39.24  14.62
 8x8x8x8x8x8        pow2      11.95  13.44  10.73   7.29   13.32  18.30  12.02  16.51
 2x4x2x4x2x4        pow2      29.00   5.53  26.23  14.76   36.31  15.28  52.04  12.02
 4x4x4x8x8x8        pow2      19.41  16.83  19.53  15.45   20.20  15.33  19.98  13.53
 8x8x8x4x4x4        pow2      22.04  21.28  21.90  16.11   24.26  26.84  26.75  25.20
 16x4x4x4x4x16      pow2      10.12  11.37  10.13   8.27   12.78  20.56  13.76  17.58
 6x6x6x6x6x6        2^a.odd   13.96  13.37  14.01  14.40   16.52  19.64  17.23  15.94
 10x10x10x10x10x10  2^a.odd    4.77   4.29   4.37   2.40    8.84  10.93  12.40   7.34
 12x10x8x6x4x2      2^a.odd    9.61  11.33   9.72   7.32       -      -      -      -
 2x4x6x8x10x12      2^a.odd   14.30  16.11  14.11  11.53   17.64   5.23  17.79   4.06
 3x3x3x3x3x3        odd       17.33   5.25  18.08   7.88       -      -      -      -
 5x5x5x5x5x5        odd       11.55  11.31  11.69   9.44       -      -      -      -
 9x9x9x9x9x9        odd        5.38   5.15   5.11   2.72       -      -      -      -
 3x5x7x7x5x3        odd       15.29  13.72  15.23  11.74       -      -      -      -
 53x4x4x4x4x4       prime     15.87  17.67  15.69  12.19   17.43  27.54  18.67  18.66
 4x4x4x4x4x53       prime      4.13   3.41   4.04   3.17       -      -      -      -

 2x2x2x2x2x2x2      pow2      14.03   3.85  14.36   8.15       -      -      -      -
 4x4x4x4x4x4x4      pow2      31.77  22.89  31.88  22.79   34.03  27.09  39.35  23.97
 8x8x8x8x8x8x8      pow2       7.65   4.44   7.40   2.68   10.04   9.27  14.14   5.70
 4x4x4x4x8x8x8      pow2      20.69  14.11  20.82  17.55   20.19  16.62  19.83  12.98
 8x8x8x8x8x8x4      pow2      12.55   9.15  11.56   6.13   12.86  18.60  16.38   9.63
 2x4x8x2x4x8x2      pow2      22.96  21.28  23.70  17.13       -      -      -      -
 6x6x6x6x6x6x6      2^a.odd   14.05  15.82  12.32   7.24   16.21  19.92  14.63  17.55
 2x3x4x5x6x7x8      2^a.odd   21.95  15.54  22.21  15.95   23.06   6.78  23.36   5.11
 10x8x6x4x6x8x10    2^a.odd    8.32   7.79   7.24   3.74   11.13  15.11  15.97   9.13
 3x3x3x3x3x3x3      odd       19.80  14.93  20.84  11.62       -      -      -      -
 5x5x5x5x5x5x5      odd       12.80  13.70  12.98   9.70       -      -      -      -
 3x5x7x3x5x7x3      odd       19.40  18.02  19.34  13.05       -      -      -      -
 53x2x2x2x2x2x2     prime     11.14  10.04  11.62   9.27       -      -      -      -
 2x2x2x2x2x2x53     prime      5.36   4.24   5.39   3.05       -      -      -      -
```

C2R:

```
                              ------- contiguous -------   ------- lane-major -------
                               K = 4         K = 8          K = 4         K = 8
 shape              class      T=1    T=8    T=1    T=8     T=1    T=8    T=1    T=8
 4x4x4x4            pow2      21.22   6.10  21.50   4.61   24.38  10.06  24.65   7.62
 8x8x8x8            pow2       8.63   5.80   8.50   7.76    8.98  11.39   9.39   8.52
 16x16x16x16        pow2       3.00   2.23   2.94   2.26    3.75   7.03   4.25   4.56
 32x32x32x32        pow2       1.82   3.29   1.73   2.50    2.50   2.44   3.67   1.39
 16x16x16x32        pow2       2.48   3.86   2.50   2.10    3.21   6.06   3.67   3.74
 32x32x32x64        pow2       1.65   2.84   1.63   2.63    2.38   1.80   3.34   0.99
 64x16x16x16        pow2       2.71   4.51   2.54   2.47    3.42   7.92   3.63   3.34
 16x16x16x64        pow2       2.08   3.12   1.98   1.54    2.60   4.70   2.88   1.87
 256x8x8x8          pow2       4.42   6.18   4.51   3.25    5.51   9.55   6.03   6.33
 8x8x8x256          pow2       2.30   2.98   2.25   2.15    3.32   6.09   4.07   5.72
 2x64x64x64         pow2       2.69   1.50   2.42   0.96    2.74   0.81   3.30   0.68
 4x32x32x32         pow2       3.18   2.81   3.07   2.84    3.33   3.66   3.93   1.86
 64x64x64x4         pow2       2.79   5.44   2.84   3.39    4.52   3.88   5.36   1.76
 128x128x8x8        pow2       3.10   4.99   3.09   3.24    3.85   4.22   5.29   1.85
 8x8x128x128        pow2       1.50   2.05   1.54   1.90    2.88   2.71   3.72   1.77
 12x12x12x12        2^a.odd    5.05   3.53   4.99   2.98    5.50   5.28   5.76   4.68
 24x24x24x24        2^a.odd    2.36   3.29   2.25   1.64    3.27   6.39   3.53   2.12
 20x20x20x20        2^a.odd    1.91   2.69   1.89   1.29    3.57   6.36   3.70   3.77
 10x12x14x16        2^a.odd    4.18   3.92   4.08   3.21    5.26   5.87   5.61   4.26
 40x30x20x10        2^a.odd    2.71   3.92   2.49   1.86    3.89   7.18   3.86   3.17
 96x24x12x6         2^a.odd    3.73   5.27   3.72   2.96    4.43   7.89   4.76   5.16
 6x12x24x96         2^a.odd    2.62   3.11   2.58   2.11    3.15   4.33   3.84   2.99
 9x9x9x9            odd        2.45   1.51   2.55   2.50       -      -      -      -
 15x15x15x15        odd        1.10   0.95   1.10   0.79       -      -      -      -
 25x25x25x25        odd        1.33   2.09   1.33   1.11       -      -      -      -
 27x9x9x9           odd        2.21   2.15   2.10   1.47       -      -      -      -
 5x7x9x11           odd        2.45   1.70   2.47   2.06       -      -      -      -
 35x15x9x5          odd        1.75   1.77   1.75   2.76       -      -      -      -
 45x45x15x15        odd        1.08   1.80   1.08   1.34       -      -      -      -
 53x16x16x16        prime      4.31   6.59   3.74   2.75    3.99   7.71   4.13   3.76
 16x53x16x16        prime      4.19   6.24   3.95   2.76    4.85   7.29   4.22   4.08
 16x16x16x53        prime      2.13   2.74   2.19   1.45       -      -      -      -
 101x8x8x8          prime      5.22   5.29   5.27   3.85    5.72   9.28   6.18   5.62
 127x12x12x12       prime      3.58   5.24   3.05   2.32    3.85   7.00   3.96   3.80

 4x4x4x4x4          pow2      23.81  10.99  23.86   7.38   21.87  13.22  24.00   9.18
 8x8x8x8x8          pow2       7.98   7.05   7.97   7.97    7.52  12.05   7.01   7.46
 16x16x16x16x16     pow2       2.06   2.93   2.06   2.50    2.86   2.16   3.71   1.04
 32x16x16x16x16     pow2       2.04   3.37   2.01   2.95    2.90   2.18   3.80   1.15
 2x4x8x16x32        pow2       5.84   4.93   5.85   4.33    6.02   1.72   6.02   0.98
 32x16x8x4x2        pow2       5.22   6.55   5.19   4.23       -      -      -      -
 16x16x16x8x8       pow2       4.41   6.62   4.05   3.36    4.47   8.92   4.14   2.29
 4x4x4x4x256        pow2       3.24   2.39   3.28   2.66    3.71   3.95   4.33   3.24
 6x6x6x6x6          2^a.odd   10.56   8.00  10.84   5.28   12.18  11.65  10.56   7.68
 12x12x12x12x12     2^a.odd    4.75   4.39   3.91   2.31    4.87   6.59   4.91   2.56
 10x10x10x10x10     2^a.odd    5.45   4.62   5.64   4.43    6.20   8.40   6.58   4.25
 20x16x12x8x4       2^a.odd    6.68   9.60   6.78   5.46    7.29  10.97   6.94   6.63
 24x12x6x12x24      2^a.odd    3.07   5.85   2.76   2.37    3.93   6.02   4.44   2.38
 5x5x5x5x5          odd        4.59   4.13   4.57   2.60       -      -      -      -
 9x9x9x9x9          odd        2.84   2.27   2.39   1.97       -      -      -      -
 15x9x7x5x3         odd        4.50   3.84   4.43   3.47       -      -      -      -
 3x5x7x9x11         odd        3.55   2.77   3.53   4.08       -      -      -      -
 15x15x15x15x15     odd        1.16   1.73   1.15   1.37       -      -      -      -
 53x8x8x8x8         prime      6.09   9.14   5.41   4.20    6.19  10.66   5.47   4.69
 8x8x53x8x8         prime      5.97   7.63   5.66   3.83    6.56  10.23   5.87   3.02
 8x8x8x8x53         prime      2.47   2.81   2.37   1.70       -      -      -      -

 4x4x4x4x4x4        pow2      22.76  13.35  23.20   9.75   22.48  16.25  23.99  10.62
 8x8x8x8x8x8        pow2       6.86   9.88   6.35   5.55    7.08  11.98   6.50   3.16
 2x4x2x4x2x4        pow2      27.32   7.25  27.71  10.22   27.38   8.48  35.04   6.47
 4x4x4x8x8x8        pow2      13.09  12.63  12.83   9.75   11.95  11.40  12.20   6.15
 8x8x8x4x4x4        pow2      15.79  13.28  15.77  11.21   13.53  19.84  13.95  13.07
 16x4x4x4x4x16      pow2       7.74   6.93   7.87   6.34    7.90  14.31   7.99   7.78
 6x6x6x6x6x6        2^a.odd   10.45  10.93  10.57   7.51   11.13  12.81  10.54   7.86
 10x10x10x10x10x10  2^a.odd    3.88   4.11   3.88   2.79    4.52   3.56   5.57   1.70
 12x10x8x6x4x2      2^a.odd    6.86   7.62   6.92   4.90       -      -      -      -
 2x4x6x8x10x12      2^a.odd   11.82  12.12  11.89   8.56    9.73   2.64  10.46   1.36
 3x3x3x3x3x3        odd       10.91   2.94  10.84   5.62       -      -      -      -
 5x5x5x5x5x5        odd        5.24   4.76   5.18   3.84       -      -      -      -
 9x9x9x9x9x9        odd        3.01   2.90   2.94   1.78       -      -      -      -
 3x5x7x7x5x3        odd        7.23   5.59   7.21   6.16       -      -      -      -
 53x4x4x4x4x4       prime     12.68  15.59  14.07   9.91   13.08  20.33  11.49  10.42
 4x4x4x4x4x53       prime      2.72   2.63   2.52   2.11       -      -      -      -

 2x2x2x2x2x2x2      pow2      12.81   3.68  13.59   6.66       -      -      -      -
 4x4x4x4x4x4x4      pow2      22.60  22.56  23.04  14.76   21.91  19.70  22.42  10.33
 8x8x8x8x8x8x8      pow2       5.31   5.10   5.30   3.00    5.56   3.67   6.30   2.30
 4x4x4x4x8x8x8      pow2      13.04  10.55  12.93  10.62   11.81  12.39  11.30   5.73
 8x8x8x8x8x8x4      pow2       8.42   9.24   8.80   5.77    7.67   5.96   8.11   2.95
 2x4x8x2x4x8x2      pow2      18.84  15.49  18.84  12.29       -      -      -      -
 6x6x6x6x6x6x6      2^a.odd    9.65  12.53   9.09   5.59    9.99  11.13   8.17   3.59
 2x3x4x5x6x7x8      2^a.odd   14.66  13.06  14.75  10.45   15.29   3.92  14.30   1.87
 10x8x6x4x6x8x10    2^a.odd    6.30   6.71   6.17   3.57    6.22   4.91   7.18   2.10
 3x3x3x3x3x3x3      odd       11.47   7.29  11.57   6.43       -      -      -      -
 5x5x5x5x5x5x5      odd        5.71   6.22   5.74   4.64       -      -      -      -
 3x5x7x3x5x7x3      odd        9.36   8.68   9.19   7.38       -      -      -      -
 53x2x2x2x2x2x2     prime     10.13   9.08  10.52   6.34       -      -      -      -
 2x2x2x2x2x2x53     prime      4.51   3.85   4.75   2.92       -      -      -      -
```

### Rank 4 to 7 — summary

```
 contract                                          cells   median   gmean    min    max   <1.0
 C2C vs MKL, 1 thread                                 88     3.27    3.09   1.07  12.15      0
 C2C vs MKL, 4 threads                                88     2.65    2.54   0.91   9.47      1
 C2C vs MKL, 8 threads                                88     2.51    2.48   0.92   9.49      1
 C2C vs FFTW, 1 thread                                88     1.03    1.10   0.48   2.93     38
 R2C vs MKL, 1 thread                                 88     5.44    6.12   1.30  31.95      0
 R2C vs MKL, 4 threads                                88     3.69    4.20   1.06  17.93      0
 R2C vs MKL, 8 threads                                88     3.19    3.80   0.99  18.47      1
 R2C vs FFTW, 1 thread                                88     1.23    1.15   0.28   3.04     30
 C2R vs MKL, 1 thread                                 88     4.43    4.78   1.10  28.02      0
 C2R vs MKL, 4 threads                                88     3.58    3.82   0.82  17.17      2
 C2R vs MKL, 8 threads                                88     3.50    3.84   0.93  18.80      1
 C2R vs FFTW, 1 thread                                88     0.91    0.83   0.25   2.91     57
 C2C contiguous batch of 4 vs MKL, 1 thread           85     3.22    3.04   1.00  10.63      0
 C2C contiguous batch of 4 vs MKL, 8 threads          85     2.91    3.03   0.98  15.32      1
 C2C contiguous batch of 8 vs MKL, 1 thread           85     3.04    2.96   1.09  10.77      0
 C2C contiguous batch of 8 vs MKL, 8 threads          85     2.11    2.23   0.95   6.61      4
 C2C lane-major batch of 4 vs MKL, 1 thread           85     6.48    6.32   1.83  26.39      0
 C2C lane-major batch of 4 vs MKL, 8 threads          85     5.72    6.22   1.84  32.46      0
 C2C lane-major batch of 8 vs MKL, 1 thread           85     8.05    8.96   3.08  42.61      0
 C2C lane-major batch of 8 vs MKL, 8 threads          85     7.82    7.84   2.60  28.16      0
 R2C contiguous batch of 4 vs MKL, 1 thread           85     5.50    6.14   1.47  31.77      0
 R2C contiguous batch of 4 vs MKL, 8 threads          85     4.96    5.59   1.10  22.89      0
 R2C contiguous batch of 8 vs MKL, 1 thread           85     5.39    6.01   1.45  31.88      0
 R2C contiguous batch of 8 vs MKL, 8 threads          85     4.31    4.44   1.02  22.79      0
 R2C lane-major batch of 4 vs MKL, 1 thread           57     8.45    9.12   3.89  36.31      0
 R2C lane-major batch of 4 vs MKL, 8 threads          57    10.09   10.44   1.22  27.54      0
 R2C lane-major batch of 8 vs MKL, 1 thread           57     9.01   10.82   4.99  52.04      0
 R2C lane-major batch of 8 vs MKL, 8 threads          57     7.73    7.71   1.03  25.20      0
 C2R contiguous batch of 4 vs MKL, 1 thread           85     4.50    4.78   1.08  27.32      0
 C2R contiguous batch of 4 vs MKL, 8 threads          85     4.93    4.79   0.95  22.56      1
 C2R contiguous batch of 8 vs MKL, 1 thread           85     4.43    4.70   1.08  27.71      0
 C2R contiguous batch of 8 vs MKL, 8 threads          85     3.24    3.53   0.79  14.76      2
 C2R lane-major batch of 4 vs MKL, 1 thread           57     5.50    5.99   2.38  27.38      0
 C2R lane-major batch of 4 vs MKL, 8 threads          57     7.03    6.50   0.81  20.33      1
 C2R lane-major batch of 8 vs MKL, 1 thread           57     5.61    6.41   2.88  35.04      0
 C2R lane-major batch of 8 vs MKL, 8 threads          57     3.74    3.50   0.68  13.07      3
```

Against MKL, one transform is ahead at one thread on every cell, C2C, R2C and C2R, and every batch is ahead at
one thread in both layouts. On threads a cell's two readings can differ by a third on this machine; 14 cells read
below 1 in one order and above it in the other, and 4 read below 1 in both:

- 15x15x15x15, C2R, 4 threads: 0.86 and 0.82
- 8x8x8x8x53, C2C contiguous batch of 8, 8 threads: 0.95 and 0.99
- 2x64x64x64, C2R lane-major batch of 4, 8 threads: 0.81 and 0.87
- 2x64x64x64, C2R lane-major batch of 8, 8 threads: 0.68 and 0.69

The lane-major C2R batch of 2x64x64x64 stays on one thread at 8 threads: with a first extent of 2 the first
axis carries no threaded verdict, and the lane-major real batch has one verdict for the first axis and the blocks.
One transform and a contiguous batch of that shape run their two blocks with all the threads on each block in
turn.

Against FFTW at one thread the gmean is 1.10 for C2C, 1.15 for R2C and 0.83 for C2R. MKL is several
times slower than FFTW on these shapes, so a lead over MKL is not a lead over FFTW. Where ours is behind FFTW:
odd extents (R2C 15x15x15x15 0.55, C2R 0.37; C2R 5x5x5x5x5 0.26), extents of 12, 15, 20 and 25 in C2C
(20x20x20x20 0.60: the cubes of these extents are behind FFTW at rank 3 with estimate plans too), and shapes of
many small extents (2x2x2x2x2x2x2: C2C 0.48, R2C 0.28, C2R 0.25). The shapes with a prime above 47 on an axis
are ahead of FFTW as a class in all three transforms (gmean 1.05 to 2.72 by rank and transform).

Ours agrees with the comparator's output to 4.5e-15 or better at every cell (the largest elementwise difference
over the largest output).

## See also

- [v1_0_Zen4_results.md](v1_0_Zen4_results.md) — AMD Zen 4 host
  (Ryzen 5 PRO 8640HS) vs FFTW 3.3.10 AVX2.
- [benchmarks_v10_FP32_14900KF.md](benchmarks_v10_FP32_14900KF.md) — single precision on this host: complex transforms
  of rank 1 to 7 and batches, on 1 to 8 threads.
- [rank4_7_FP64_14900KF.md](rank4_7_FP64_14900KF.md) — rank 4 to 7 on this host: the tables by rank
  and class.
