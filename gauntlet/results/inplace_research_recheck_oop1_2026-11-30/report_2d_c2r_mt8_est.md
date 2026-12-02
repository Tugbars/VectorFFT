# gauntlet report (2D)

run: `inplace_research_recheck_oop1_2026-11-30`  contract: 2D c2r interleaved, natural, out of place, K=1_c2r_mt8_est  cells: 10 listed, 10 benched, comparator: MKL DFTI 2D (out of place)

control cell 64x64: 4 readings, 0.807..0.906

threaded plans that ran serial (engaged = 0 at both flips): 1: 10x10


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
       10x10  2.5          chain  -                113         56    0.49     14.7  4.8e-16
     270x588  2.3^3.5      chain  -              33580      56138    1.38    204.2  1.6e-15
      588x18  2^2.3.7^2    chain  -               8804      19606    2.12     40.2  1.4e-15
     588x588  2^2.3.7^2    chain  -              75945     120486    1.38    209.4  1.8e-15
     1050x10  2.3.5^2.7    chain  -               8472      21927    2.06     41.4  1.1e-15
     1050x18  2.3.5^2.7    chain  -              13009      36893    2.81     51.6  1.3e-15
    1050x150  2.3.5^2.7    chain  -              49556      68938    1.30    137.2  1.9e-15
      2058x6  2.3.7^3      chain  -              12676      24117    1.89     33.1  1.1e-15
     8750x18  2.5^4.7      chain  -              83004     203864    2.34     81.9  1.7e-15
     8750x42  2.5^4.7      chain  -             141130     255040    1.56    120.4  1.6e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 chain                           10      1      1   1.30   1.72   2.81    1.59
 ALL                             10      1      1   1.30   1.72   2.81    1.59
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     10      1      1   1.30   1.72   2.81    1.59
 ALL                             10      1      1   1.30   1.72   2.81    1.59
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                   5      0      0   1.30   1.38   2.34    1.55
 4097..65536                      4      0      0   1.89   2.09   2.81    2.19
 <= 256 points                    1      1      1   0.49   0.49   0.49    0.49
 ALL                             10      1      1   1.30   1.72   2.81    1.59
```


worst 10: 10x10 (chain 0.49), 1050x150 (chain 1.30), 270x588 (chain 1.38), 588x588 (chain 1.38), 8750x42 (chain 1.56), 2058x6 (chain 1.89), 1050x10 (chain 2.06), 588x18 (chain 2.12), 8750x18 (chain 2.34), 1050x18 (chain 2.81)
best 5: 1050x18 (chain 2.81), 8750x18 (chain 2.34), 588x18 (chain 2.12), 1050x10 (chain 2.06), 2058x6 (chain 1.89)
