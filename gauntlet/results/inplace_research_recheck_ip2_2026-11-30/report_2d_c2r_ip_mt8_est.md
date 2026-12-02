# gauntlet report (2D)

run: `inplace_research_recheck_ip2_2026-11-30`  contract: 2D c2r interleaved, natural, in place, K=1_c2r_ip_mt8_est  cells: 10 listed, 10 benched, comparator: MKL DFTI 2D (in place)

control cell 64x64: 4 readings, 0.969..1.094

threaded plans that ran serial (engaged = 0 at both flips): 1: 10x10


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
       10x10  2.5          chain  -                133         56    0.41     12.5  4.8e-16
     270x588  2.3^3.5      chain  -              49448      55750    0.93    138.7  1.6e-15
      588x18  2^2.3.7^2    chain  -              12567      16785    1.26     28.1  1.4e-15
     588x588  2^2.3.7^2    chain  -             103245     131245    1.20    154.0  1.8e-15
     1050x10  2.3.5^2.7    chain  -              13589      22959    1.62     25.8  1.1e-15
     1050x18  2.3.5^2.7    chain  -              19671      26285    1.18     34.1  1.3e-15
    1050x150  2.3.5^2.7    chain  -              68300      72104    1.05     99.5  1.9e-15
      2058x6  2.3.7^3      chain  -              18829      34165    1.77     22.3  1.1e-15
     8750x18  2.5^4.7      chain  -             114816     204818    1.78     59.2  1.7e-15
     8750x42  2.5^4.7      chain  -             200780     246670    1.20     84.6  1.6e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 chain                           10      1      2   0.93   1.20   1.78    1.16
 ALL                             10      1      2   0.93   1.20   1.78    1.16
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     10      1      2   0.93   1.20   1.78    1.16
 ALL                             10      1      2   0.93   1.20   1.78    1.16
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                   5      0      1   0.93   1.20   1.78    1.20
 4097..65536                      4      0      0   1.18   1.44   1.77    1.44
 <= 256 points                    1      1      1   0.41   0.41   0.41    0.41
 ALL                             10      1      2   0.93   1.20   1.78    1.16
```


worst 10: 10x10 (chain 0.41), 270x588 (chain 0.93), 1050x150 (chain 1.05), 1050x18 (chain 1.18), 8750x42 (chain 1.20), 588x588 (chain 1.20), 588x18 (chain 1.26), 1050x10 (chain 1.62), 2058x6 (chain 1.77), 8750x18 (chain 1.78)
best 5: 8750x18 (chain 1.78), 2058x6 (chain 1.77), 1050x10 (chain 1.62), 588x18 (chain 1.26), 588x588 (chain 1.20)
