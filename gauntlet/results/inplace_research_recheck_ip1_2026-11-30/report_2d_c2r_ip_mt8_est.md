# gauntlet report (2D)

run: `inplace_research_recheck_ip1_2026-11-30`  contract: 2D c2r interleaved, natural, in place, K=1_c2r_ip_mt8_est  cells: 10 listed, 10 benched, comparator: MKL DFTI 2D (in place)

control cell 64x64: 4 readings, 0.976..1.028

threaded plans that ran serial (engaged = 0 at both flips): 1: 10x10


## every shape

```
       shape  N1 factors   route  served       ours ns     cmp ns       x   GFLOPS   rt err
       10x10  2.5          chain  -                132         55    0.42     12.6  4.8e-16
     270x588  2.3^3.5      chain  -              48936      61062    1.21    140.1  1.6e-15
      588x18  2^2.3.7^2    chain  -              11513      14906    1.06     30.7  1.4e-15
     588x588  2^2.3.7^2    chain  -             103264     100645    0.97    154.0  1.8e-15
     1050x10  2.3.5^2.7    chain  -              13256      23433    1.59     26.5  1.1e-15
     1050x18  2.3.5^2.7    chain  -              18728      23923    1.19     35.8  1.3e-15
    1050x150  2.3.5^2.7    chain  -              67652      63766    0.94    100.5  1.9e-15
      2058x6  2.3.7^3      chain  -              18089      32341    1.76     23.2  1.1e-15
     8750x18  2.5^4.7      chain  -             114388     208280    1.79     59.4  1.7e-15
     8750x42  2.5^4.7      chain  -             193470     252965    1.25     87.8  1.6e-15
```


## by route (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 chain                           10      1      3   0.94   1.20   1.79    1.14
 ALL                             10      1      3   0.94   1.20   1.79    1.14
```


## by column class (N1) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 even column                     10      1      3   0.94   1.20   1.79    1.14
 ALL                             10      1      3   0.94   1.20   1.79    1.14
```


## by size (points) (worse of the two flips)
```
                              cells   <0.8   <1.0    p10    med    p90   gmean
 > 65536 points                   5      0      2   0.94   1.21   1.79    1.20
 4097..65536                      4      0      0   1.06   1.39   1.76    1.37
 <= 256 points                    1      1      1   0.42   0.42   0.42    0.42
 ALL                             10      1      3   0.94   1.20   1.79    1.14
```


worst 10: 10x10 (chain 0.42), 1050x150 (chain 0.94), 588x588 (chain 0.97), 588x18 (chain 1.06), 1050x18 (chain 1.19), 270x588 (chain 1.21), 8750x42 (chain 1.25), 1050x10 (chain 1.59), 2058x6 (chain 1.76), 8750x18 (chain 1.79)
best 5: 8750x18 (chain 1.79), 2058x6 (chain 1.76), 1050x10 (chain 1.59), 8750x42 (chain 1.25), 270x588 (chain 1.21)
