# gauntlet report (2D)

run: `inplace_research_recheck_oop2_2026-11-30`  contract: 2D c2r interleaved, natural, out of place, K=1_c2r_mt8_est  cells: 10 listed, 10 benched, comparator: MKL DFTI 2D (out of place)

control cell 64x64: 4 readings, 0.795..0.846

threaded plans that ran serial (engaged = 0 at both flips): 1: 10x10


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
       10x10  2.5          chain  -                113         56    0.49     14.7  4.8e-16
     270x588  2.3^3.5      chain  -              33748      49448    1.32    203.2  1.6e-15
      588x18  2^2.3.7^2    chain  -               8932      20875    2.28     39.6  1.4e-15
     588x588  2^2.3.7^2    chain  -              74891     118954    1.43    212.4  1.8e-15
     1050x10  2.3.5^2.7    chain  -               8514      20473    2.17     41.2  1.1e-15
     1050x18  2.3.5^2.7    chain  -              13240      39170    2.87     50.7  1.3e-15
    1050x150  2.3.5^2.7    chain  -              49976      71734    1.29    136.0  1.9e-15
      2058x6  2.3.7^3      chain  -              12804      26054    1.96     32.8  1.1e-15
     8750x18  2.5^4.7      chain  -              80860     211670    2.53     84.1  1.7e-15
     8750x42  2.5^4.7      chain  -             142020     257565    1.76    119.6  1.6e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 chain                           10      1      1   1.29   1.86   2.87    1.65
 ALL                             10      1      1   1.29   1.86   2.87    1.65
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     10      1      1   1.29   1.86   2.87    1.65
 ALL                             10      1      1   1.29   1.86   2.87    1.65
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                   5      0      0   1.29   1.43   2.53    1.61
 4097..65536                      4      0      0   1.96   2.22   2.87    2.29
 <= 256 points                    1      1      1   0.49   0.49   0.49    0.49
 ALL                             10      1      1   1.29   1.86   2.87    1.65
```


worst 10: 10x10 (chain 0.49), 1050x150 (chain 1.29), 270x588 (chain 1.32), 588x588 (chain 1.43), 8750x42 (chain 1.76), 2058x6 (chain 1.96), 1050x10 (chain 2.17), 588x18 (chain 2.28), 8750x18 (chain 2.53), 1050x18 (chain 2.87)
best 5: 1050x18 (chain 2.87), 8750x18 (chain 2.53), 588x18 (chain 2.28), 1050x10 (chain 2.17), 2058x6 (chain 1.96)
